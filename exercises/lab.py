#!/usr/bin/env python3
"""Chapter mini-labs: deterministic examples; no model downloads or GPU training.

The outputs are synthetic calculations, not model measurements. In particular,
do not use the old chapter 8 holdout for choosing hyperparameters.
"""
import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)

def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def strict(raw):
    def pairs(rows):
        d = {}
        for k, v in rows:
            if k in d:
                raise ValueError("duplicate key")
            d[k] = v
        return d
    try:
        x = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
    except (ValueError, TypeError):
        return None
    if not isinstance(x, dict) or set(x) != {"category", "priority", "evidence"}:
        return None
    if (x["category"] not in ("billing", "access", "delivery", "unknown")
        or x["priority"] not in ("urgent", "normal", "hold")
        or x["evidence"] not in ("S1", "S2")):
        return None
    return x

# This evaluation set is an illustrative fixture, not the chapter 8 held-out set.
GOLD = [
    {"category": "billing", "priority": "urgent", "evidence": "S2"},
    {"category": "delivery", "priority": "normal", "evidence": "S1"},
    {"category": "unknown", "priority": "hold", "evidence": "S2"},
    {"category": "access", "priority": "normal", "evidence": "S1"},
]
RAW = [
    json.dumps(GOLD[0]),
    "```json\n" + json.dumps(GOLD[1]) + "\n```",
    json.dumps(dict(GOLD[2], priority="urgent")),
    json.dumps(GOLD[3]),
]

def score(raws, expected):
    if len(raws) != len(expected):
        raise ValueError("responses must cover exactly the intended cases")
    out = {k: 0 for k in ("schema", "category", "priority", "evidence", "all")}
    out["denominator"] = len(expected)
    for raw, want in zip(raws, expected):
        got = strict(raw)
        if got is not None:
            out["schema"] += 1
            for k in ("category", "priority", "evidence"):
                out[k] += got[k] == want[k]
            out["all"] += got == want
    return out

def kl(p, q):
    if len(p) != len(q) or any(x <= 0 for x in p + q):
        raise ValueError("use matching positive probability vectors")
    if not math.isclose(sum(p), 1) or not math.isclose(sum(q), 1):
        raise ValueError("probabilities must sum to one")
    return sum(a * math.log(a / b) for a, b in zip(p, q))

def stats(xs):
    mean = sum(xs) / len(xs)
    sd = math.sqrt(sum((x-mean)**2 for x in xs)/len(xs))
    return {"mean": mean, "population_std": sd,
            "advantages": [(x-mean)/sd if sd else 0.0 for x in xs]}

def ch01():
    scores = [0.1, 1.3, -0.2]
    exp = [math.exp(x-max(scores)) for x in scores]
    return {"tokens": ["<EOS>", "確認", "配送"], "logits": scores,
            "probabilities": [x/sum(exp) for x in exp],
            "greedy_token": ["<EOS>", "確認", "配送"][scores.index(max(scores))]}

def ch02():
    sentence = "請求書を確認"
    vocab = ["請求書", "請求", "書", "を", "確認"]
    rest, ids = sentence, []
    while rest:
        t = max((v for v in vocab if rest.startswith(v)), key=len)
        ids.append(vocab.index(t))
        rest = rest[len(t):]
    return {"text": sentence, "utf8_bytes": len(sentence.encode()), "toy_vocab": vocab,
            "ids": ids, "roundtrip": "".join(vocab[i] for i in ids),
            "toy_dialogue_template": ["<system>", "分類せよ", "<user>", sentence, "<assistant>"]}

def ch03():
    config = {"architecture": "toy", "dtype": "float16", "shape": [8, 4]}
    tensor_bytes = math.prod(config["shape"])*2
    # This is a model-free contract calculation, not a valid Safetensors file.
    return {"manifest": config, "manifest_sha256": digest(config),
            "tensor_payload_bytes": tensor_bytes, "not_included": ["headers", "alignment", "cache"]}

def ch04():
    return {"case_ids": ["toy-%d" % n for n in range(1, 5)],
            "dataset_sha256": digest(GOLD), "strict_scores": score(RAW, GOLD)}

def ch05():
    train = [{"family":"A","id":"a1"}, {"family":"A","id":"a2"}, {"family":"B","id":"b1"}]
    bad = [{"family":"A","id":"a3"}]
    good = [{"family":"C","id":"c1"}]
    def overlap(a,b):
        return sorted({x["family"] for x in a} & {x["family"] for x in b})
    return {"row_ids_disjoint": not {x["id"] for x in train}&{x["id"] for x in bad},
            "bad_family_overlap": overlap(train,bad), "good_family_overlap": overlap(train,good)}

def ch06():
    candidates = [json.dumps(GOLD[0]), '{"category":"billing","priority":"urgent","evidence":"S3"}',
                  json.dumps(dict(GOLD[1], priority="urgent"))]
    checked = [{"parsed": strict(r) is not None, "gold_match": strict(r) == g}
               for r,g in zip(candidates, [GOLD[0],GOLD[0],GOLD[1]])]
    return {"candidate_checks": checked, "accepted": sum(c["gold_match"] for c in checked),
            "note": "gold comparison represents a fixture oracle, not model-generated labels"}

def ch07():
    teacher = [0.7,0.2,0.1]
    original = [0.4,0.3,0.3]
    closer = [0.6,0.25,0.15]
    return {"teacher":teacher, "student_before":original,"student_after_fixture":closer,
            "KL_before":kl(teacher,original),"KL_after":kl(teacher,closer)}

def ch08():
    a, b = [[1],[2]], [[3,4]]
    w = [[0.5,0.5],[0.5,0.5]]
    delta = [[row[0]*x for x in b[0]] for row in a]
    return {"base":w,"rank":1,"A":a,"B":b,"delta":delta,
            "merged": [[w[i][j]+delta[i][j] for j in range(2)] for i in range(2)],
            "note":"matrix illustration; no training (scale=1)"}

def ch09():
    xs = [-1,-0.52,-0.11,0,0.07,0.3,0.89,1]
    # signed levels include zero, 15 of 16 codes, an illustrative scalar grid.
    grids = {"uniform_toy":[i/7 for i in range(-7,8)],
             "denser_near_zero_toy":[-1,-.7,-.45,-.3,-.2,-.1,-.04,0,.04,.1,.2,.3,.45,.7,1]}
    out = {}
    for name,levels in grids.items():
        q = [min(levels, key=lambda a:abs(a-x)) for x in xs]
        out[name] = {"reconstructed":q, "mse":sum((a-b)**2 for a,b in zip(xs,q))/len(xs)}
    return {"input":xs,"quantizers":out,"note":"illustrative grids, neither exact NF4 nor MLX affine"}

def fit(lr, steps, train):
    w=0.0
    for _ in range(steps):
        grad=sum(2*x*(w*x-y) for x,y in train)/len(train)
        w -= lr*grad
    return w

def mse(w, rows):
    return sum((w*x-y)**2 for x,y in rows)/len(rows)

def ch10():
    train=[(1,2),(2,4)]
    valid=[(3,5.8)]
    return {"fixed_steps": 6, "trials":[{"lr":lr, "weight":(w:=fit(lr,6,train)),
            "train_loss":mse(w,train),"valid_loss":mse(w,valid)} for lr in (.01,.1,.5)]}

def ch11():
    m,n,r=768,768,8
    return {"matrix_shape":[m,n],"rank":r,"full_trainable":m*n,
            "lora_trainable":r*(m+n),"ratio":r*(m+n)/(m*n),
            "note":"one dense matrix, excludes biases/optimizer states"}

def ch12():
    train=[(1,2),(2,4)]; valid=[(3,5.8)]; final=[(4,8.1)]
    space=[.01,.02,.05,.1,.2]
    tested=[]
    for lr in space[:3]:
        w=fit(lr,10,train)
        tested.append({"lr":lr,"w":w,"valid_loss":mse(w,valid)})
    best=min(tested,key=lambda x:x["valid_loss"])
    return {"budget":3,"tested":tested,"selected_lr":best["lr"],
            "once_only_final_loss":mse(best["w"],final),"final_evaluations":1}

def ch13():
    a={"format":(9,10),"decision":(2,5)}
    b={"format":(7,10),"decision":(4,5)}
    return {"task_counts":{k:{"A":list(a[k]),"B":list(b[k])} for k in a},
            "micro":{"A":sum(x[0] for x in a.values())/sum(x[1] for x in a.values()),
                     "B":sum(x[0] for x in b.values())/sum(x[1] for x in b.values())},
            "macro":{"A":sum(x[0]/x[1] for x in a.values())/len(a),
                     "B":sum(x[0]/x[1] for x in b.values())/len(b)}}

def ch14():
    lora = [json.dumps(GOLD[0]),json.dumps(GOLD[1]),json.dumps(dict(GOLD[2],priority="normal")),json.dumps(GOLD[3])]
    constrained = [RAW[0],json.dumps(GOLD[1]),RAW[2],RAW[3]]
    return {"fixtures": {"base_unconstrained":score(RAW,GOLD),
                         "lora_unconstrained":score(lora,GOLD),
                         "base_constrained":score(constrained,GOLD),
                         "lora_constrained":score(lora,GOLD)},
            "note":"four preconstructed response fixtures; no model or decoding constraint used"}

def ch15():
    base={"revision":"toy-base-v1","format":"float16","shape":[2,2]}
    adapter={"base_sha256":digest(base),"rank":1,"weights":[1,2,3,4]}
    other=dict(base,revision="toy-base-v2")
    return {"base":base,"adapter":adapter,"match":adapter["base_sha256"]==digest(base),
            "other_revision_match":adapter["base_sha256"]==digest(other),
            "deployment_manifest_sha256":digest({"base":base,"adapter":adapter,"merge":False})}

def ch16():
    experts=8; top_k=2; weights=100; shared=50
    routes=[[1,3],[0,1],[1,3],[1,4]]
    loads=[sum(i in r for r in routes) for i in range(experts)]
    return {"toy_dense_weights":shared+top_k*weights,
            "moe_total_weights":shared+experts*weights,
            "moe_active_weights_per_token":shared+top_k*weights,
            "expert_token_counts":loads,"routed_expert_calls":sum(loads)}

def ch17():
    n=10_000_000
    d=200_000_000
    def cosine(step,total):
        return .5*(1+math.cos(math.pi*step/total))
    def wsd(step,total):
        return min(1, max(0, (total-step)/(total*.25)))
    return {"dense_parameters":n,"tokens":d,"approximate_flops_6ND":6*n*d,
            "lr_multiplier_at_steps_0_25_50_75_100":
                {"cosine":[cosine(s,100) for s in range(0,101,25)],
                 "toy_stable_decay_no_warmup":[wsd(s,100) for s in range(0,101,25)]}}

def ch18():
    original=["請求 について","請求　について","配送の確認","配送の確認"]
    normalized=[re.sub(r"\s+"," ",unicodedata.normalize("NFKC",x)).strip() for x in original]
    unique=list(dict.fromkeys(normalized))
    return {"original_documents":len(original),"normalized_unique":len(unique),
            "deduped":unique,"normalization":"NFKC+whitespace; illustrative, retain originals separately"}

def ch19():
    beta=.1
    chosen,rejected,ref_chosen,ref_rejected=-1.0,-1.5,-1.2,-1.3
    z=beta*((chosen-rejected)-(ref_chosen-ref_rejected))
    loss=max(-z,0)+math.log1p(math.exp(-abs(z)))
    return {"DPO_logit":z,"DPO_loss":loss,"GRPO_toy_group":stats([1,0,1,0]),
            "equal_reward_group":stats([1,1,1]),"note":"no optimizer step"}

def ch20():
    c=[{"format":1,"correct":0},{"format":0,"correct":1},{"format":1,"correct":1}]
    return {"candidates":c,"format_only":[x["format"] for x in c],
            "strict_joint":[x["format"]*x["correct"] for x in c],
            "format_only_wrong_candidate_reward":c[0]["format"]}

def simulate(actions):
    state={"ticket":"unreviewed","read":False}
    trace=[]
    for x in actions:
        op=x.get("op")
        if x=={"op":"read","id":"toy-1"}:
            state["read"]=True
            trace.append("read_accepted")
        elif x=={"op":"update","id":"toy-1","classification":"billing"} and state["read"]:
            state["ticket"]="billing";trace.append("update_accepted")
        else:
            trace.append("rejected")
    return {"trace":trace,"final":state["ticket"],"achieved":state["ticket"]=="billing"}

def ch21():
    read={"op":"read","id":"toy-1"}; update={"op":"update","id":"toy-1","classification":"billing"}
    return {"update_without_read":simulate([update]),"ordered":simulate([read,update]),
            "wrong_id":simulate([read,dict(update,id="other")]),"external_side_effects":False}

def ch22():
    prefixes=[{"prefix":"固定された教師系列","teacher":[.8,.2],"student":[.6,.4]},
              {"prefix":"学習側が生成した別系列","teacher":[.3,.7],"student":[.5,.5]}]
    return {"conditional_kl":[{"prefix":p["prefix"],"KL":kl(p["teacher"],p["student"])} for p in prefixes],
            "budgets_fixture":[{"thinking_tokens":16,"correct":2},{"thinking_tokens":32,"correct":3},
                               {"thinking_tokens":64,"correct":3}],
            "note":"fixed probability fixtures, not teacher sampling or actual accuracy"}

def ch23():
    a=[1,0,1,1,0,1];b=[1,1,1,0,0,1]
    diff=[y-x for x,y in zip(a,b)]
    rng=random.Random(7)
    samples=sorted(sum(rng.choice(diff) for _ in diff)/len(diff) for _ in range(2000))
    return {"rows":len(diff),"paired_difference_B_minus_A":sum(diff)/len(diff),
            "paired_bootstrap_percentile_95":[samples[50],samples[1950]],
            "note":"illustrative percentile interval, cases assumed independent"}

def ch24():
    prompt=256; output=64
    warm_prefill=0.5;decode=2.0
    total_w=31_000_000_000
    return {"weights_bf16_bytes_only":total_w*2,
            "weights_q4_ideal_bytes_only":total_w//2,
            "fixture_prefill_tokens_per_second":prompt/warm_prefill,
            "fixture_decode_tokens_per_second":output/decode,
            "note":"synthetic durations, exclude overhead/scale/working memory"}

def ch25():
    base=[1.0,2.0,3.0]; a=[2.0,1.5,3.4]; b=[0.5,2.6,3.2]
    da=[x-y for x,y in zip(a,base)];db=[x-y for x,y in zip(b,base)]
    avg=[(x+y)/2 for x,y in zip(a,b)]
    return {"base":base,"task_a_delta":da,"task_b_delta":db,"weight_average":avg,
            "opposed_delta_indices":[i for i,(x,y) in enumerate(zip(da,db)) if x*y<0],
            "note":"basic task vectors; not TIES/DARE implementation"}

def ch26():
    # Deliberately invented report for comparison; no claimed performance.
    model={"name":"toy-report","initial_weights":"random","total_params":31_000_000_000,
           "active_params_per_token":3_000_000_000,"posttraining":["SFT","RL"],
           "benchmark":{"name":"fixture","revision":"unspecified","score":None}}
    return {"report":model,"bf16_payload_bytes":model["total_params"]*2,
            "comparable_benchmark":False,"missing_fields":["benchmark revision","sampling settings","measurement"]}

LABS = {i: globals()["ch%02d"%i] for i in range(1,27)}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("chapter",type=int,choices=range(1,27))
    args=p.parse_args(argv)
    print(dump({"chapter":args.chapter,"evidence":"synthetic_calculation_only","result":LABS[args.chapter]()}))

if __name__=="__main__":
    main()
