"""Synthetic Japanese support tickets; distinct scenario families per split."""
import json
from pathlib import Path

SYSTEM = """問い合わせを分類する担当です。次のキーだけを持つJSONオブジェクト1個を出力してください。categoryはbilling（請求）、access（ログイン・権限）、delivery（配送）、unknown（判断材料不足）。priorityはurgent、normal、hold。現在進行中の全体停止、締切が本日、または実際の二重引落しをurgentとし、単なる希望や解決済みの障害はnormal。材料不足はunknownかつhold。evidenceは判断根拠の文番号を1個（S1かS2）。過去の状況や挨拶ではなく現在の状況に基づいてください。"""
# family, current finding, decoy, category, priority. All are fictional.
TRAIN = [
    ("invoice-tax", "請求書に消費税の内訳が載っていないので明細がほしい。", "荷物は受け取った。", "billing", "normal"),
    ("monthly-invoice", "先月分の利用明細を再発行してほしい。", "ログインはできている。", "billing", "normal"),
    ("duplicate-card", "カード明細で同一注文の引落しが2件とも確定した。", "梱包は正常だった。", "billing", "urgent"),
    ("invoice-today", "本日締め切りの経理処理に必要な領収書が届かない。", "来週から席を移す。", "billing", "urgent"),
    ("password-reset", "自分のパスワードの再設定メールが届かない。", "配送には問題ない。", "access", "normal"),
    ("admin-outage", "現在、営業部全員が認証を通れず作業が停止している。", "請求日は来週。", "access", "urgent"),
    ("member-role", "新しい担当者に閲覧権限を追加したい。", "明細を昨日受け取った。", "access", "normal"),
    ("access-today", "今日が提出期限だが必要な管理画面に入れない。", "配送先は登録済み。", "access", "urgent"),
    ("tracking", "来週届く予定の荷物の追跡番号を教えてほしい。", "昨日の認証障害はもう直った。", "delivery", "normal"),
    ("shipping-address", "発送前の注文の届け先を変更したい。", "カードの有効期限は十分にある。", "delivery", "normal"),
    ("missing-timecritical", "今日使う部品が配達されず、今日の作業に間に合わない。", "請求は1件だけだった。", "delivery", "urgent"),
    ("urgent-misroute", "今日が納品期限だが、荷物が別の県に届いている。", "管理画面には入れる。", "delivery", "urgent"),
    ("bare-please", "とにかく困っています。確認してください。", "お世話になっております。", "unknown", "hold"),
    ("bare-reference", "例の件はどうなりましたか。", "担当者宛です。", "unknown", "hold"),
    ("bare-id", "問い合わせ番号だけ送ります。内容は未記入です。", "急ぎという表題だけ付けました。", "unknown", "hold"),
]
VALID = [
    ("credit-date", "返金がいつ明細に出るかを知りたい。", "アカウントは利用中。", "billing", "normal"),
    ("mfa", "自分の二段階認証だけ変更したい。", "手荷物は予定どおり届いた。", "access", "normal"),
    ("package-count", "届いた箱の数が注文より少ない。", "支払い済みです。", "delivery", "normal"),
    ("unreadable", "肝心の問い合わせ内容が文字化けして読めません。", "お疲れさまです。", "unknown", "hold"),
    ("department-sso", "いま支店全員がサインインできず業務が止まっている。", "明細は来月届く。", "access", "urgent"),
]
TEST = [
    ("receipt-account", "領収書に記載する宛名を訂正したい。", "アカウントは利用できる。", "billing", "normal"),
    ("bank-double", "振込台帳で一つの注文に対する二重引落しを確認した。", "登録住所を昨日確かめた。", "billing", "urgent"),
    ("tax-deadline", "税務提出の期限が今日だが支払証明書が見当たらない。", "倉庫には連絡済み。", "billing", "urgent"),
    ("plan-charge", "契約変更後の初回請求にいくら計上されるか知りたい。", "荷物は発送された。", "billing", "normal"),
    ("viewer-lock", "共有ページを開くと自分だけアクセス拒否になります。", "配送予定は来週です。", "access", "normal"),
    ("operator-directory", "朝から全オペレーターが認証エラーで受注を処理できない。", "請求締めはまだ先。", "access", "urgent"),
    ("role-expiry", "今日の提出に使う共有庫で私の権限が期限切れになった。", "先月の請求書は受領した。", "access", "urgent"),
    ("login-recovered", "昨日は認証で全員が止まったが復旧済みで、今は新入社員の権限追加だけお願いしたい。", "急ぎの配送はない。", "access", "normal"),
    ("carrier-option", "輸送業者を指定できますか。納入は来月です。", "先週はログインが停止したが復旧している。", "delivery", "normal"),
    ("delivery-returned", "本日必着の機材が持ち戻りになり、まだ受け取れない。", "支払証明は取得済み。", "delivery", "urgent"),
    ("locker", "宅配ロッカーで受け取る手順を知りたい。", "決済に問題はない。", "delivery", "normal"),
    ("holiday-shipping", "祝日の配達を希望していますが必着日ではありません。", "古い決済エラーは解消済み。", "delivery", "normal"),
    ("only-greeting", "よろしくお願いします。詳細はまた送ります。", "先日の連絡への返信です。", "unknown", "hold"),
    ("only-urgent", "重要というメモだけで、内容が書いていない。", "できれば今日お願いします。", "unknown", "hold"),
    ("vague-stopped", "うまく動かないのですが、何が動かないかは書いていません。", "先月は利用できた。", "unknown", "hold"),
    ("empty-subject", "タイトルが空欄で、本文では相談対象を指定していない。", "担当変更のお知らせです。", "unknown", "hold"),
]
PREFIX = ("現状：", "サポート窓口へ：", "新規の相談です。", "利用者からの申告：")
SUFFIX = ("", " 確認をお願いします。", " 回答をお待ちします。", " 状況を共有します。")


def records():
    for split, rows, variants in (("train", TRAIN, 4), ("valid", VALID, 1), ("test", TEST, 1)):
        for i, (family, focus, decoy, category, priority) in enumerate(rows):
            for variant in range(variants):
                first = (i + variant) % 2 == 0
                a = PREFIX[variant] + focus + SUFFIX[variant]
                lines = [a, decoy] if first else [decoy, a]
                yield split, {
                    "id": f"{family}-{variant}",
                    "family": family,
                    "ticket": "\n".join(f"S{j}: {text}" for j, text in enumerate(lines, 1)),
                    "expected": {"category": category, "priority": priority, "evidence": "S1" if first else "S2"},
                }


def messages(row, answer=False):
    turns = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["ticket"]}]
    if answer:
        turns.append({"role": "assistant", "content": json.dumps(row["expected"], separators=(",", ":"))})
    return turns


def prepare(root):
    """Build only train/valid files in the training directory. Test stays separate."""
    root = Path(root)
    (root / "train-data").mkdir(parents=True, exist_ok=True)
    data = list(records())
    for split in ("train", "valid", "test"):
        dest = root / ("held-out.jsonl" if split == "test" else f"train-data/{split}.jsonl")
        with dest.open("w", encoding="utf-8") as f:
            for name, row in data:
                if name == split:
                    item = row if split == "test" else {"messages": messages(row, answer=True)}
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
