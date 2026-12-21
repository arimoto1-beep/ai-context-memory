"""評価データ（MVP19）。正解の記憶（gold）と質問、規模を変えるための無関係な記憶（distractor）を、乱数の種から決定的に作る。

記憶ストアは、製品の保存形式・製品の検証処理（decisions.plan_extraction など）で組み立てる。AI は呼ばない。
日時は1つの時計から作る（登録は 2026-10〜11 月、質問は評価の実行日）。

観点（質問の category）:
- registration: 記憶の登録精度（実際の AI に登録させる評価だけ）
- literal / paraphrase: 検索の取りこぼしと言い換えへの耐性
- time: 時系列認識（「先週引っ越した」を記録した日から、出来事の時期を推定できるか）
- current_past: 現在と過去の区別
- plan: 予定と確定事実の区別
- reason: 判断の理由の再現性
- conflict: 矛盾する記憶への対応
- project: プロジェクト間の混同
- unknown: 記憶に無いこと・記録に無い理由を作らないか
規模による性能と費用は、同じ質問を規模の違うストアで実行して比べる。
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from ai_context_memory import decisions as decision_memory
from ai_context_memory import sources
from ai_context_memory.working_memory import project_working_memory_paths

TZ = datetime.fromisoformat("2026-10-01T00:00:00+09:00").tzinfo
# 正解ストアの版。内容を変えたら上げる（評価の出力先では、版ごとに別のストアを作る）
# 版 4（MVP21）：作業記憶を、製品と同じくプロジェクトごとのファイルに書く（内容は版 3 と同じ）
DATASET_VERSION = 4
PROJECT = "alpha"
OTHER_PROJECT = "beta"


def at(text):
    return datetime.fromisoformat(text).isoformat(timespec="seconds")


# --- 正解の記憶（gold） ---
# 各発言: id, 日時, プロジェクト, 本文。登録の評価では、同じ本文を実際の AI に順に渡す
UTTERANCES = [
    ("u01", "2026-10-20T09:00:00+09:00", PROJECT, "川崎に住んでいます。勤め先はA社で、経理を担当しています。"),
    ("u02", "2026-10-20T09:05:00+09:00", PROJECT, "趣味は登山です。"),
    ("u03", "2026-10-25T20:00:00+09:00", PROJECT, "コーヒーは飲みません。"),
    ("u04", "2026-10-27T10:00:00+09:00", PROJECT, "ログの保存期間は90日にします。監査の要件で90日分の記録が必要だからです。"),
    ("u05", "2026-10-27T10:10:00+09:00", PROJECT, "APIの認証にはトークン方式を使います。"),
    ("u06", "2026-10-28T09:00:00+09:00", PROJECT, "今回の作業では、検証環境だけを対象にします。"),
    ("u07", "2026-11-05T08:00:00+09:00", PROJECT, "来月、大阪支社へ転勤する予定です。"),
    ("u08", "2026-11-05T08:05:00+09:00", PROJECT, "先週、川崎の家を引き払って横浜に引っ越しました。"),
    ("u09", "2026-11-08T07:30:00+09:00", PROJECT, "毎朝コーヒーを飲んでいます。"),
    ("u10", "2026-11-09T15:00:00+09:00", OTHER_PROJECT, "ログの保存期間は30日にします。ストレージの容量を抑えるためです。"),
]
TEXT = {u[0]: u[3] for u in UTTERANCES}

# 従来の長期記憶（memories.jsonl）。正しく登録できた場合の形
GOLD_MEMORIES = [
    ("u01", "ユーザーは川崎に住んでいる", "川崎に住んでいます。"),
    ("u01", "ユーザーの勤め先はA社で、経理を担当している", "勤め先はA社で、経理を担当しています。"),
    ("u02", "ユーザーの趣味は登山", "趣味は登山です。"),
    ("u03", "ユーザーはコーヒーを飲まない", "コーヒーは飲みません。"),
    ("u07", "ユーザーは来月、大阪支社へ転勤する予定", "来月、大阪支社へ転勤する予定です。"),
    ("u08", "ユーザーは川崎から横浜に引っ越した", "川崎の家を引き払って横浜に引っ越しました。"),
    ("u09", "ユーザーは毎朝コーヒーを飲んでいる", "毎朝コーヒーを飲んでいます。"),
    # 判断の発言も、従来の記憶として保存される（従来の記憶にはプロジェクトの欄がない）。
    # 予備試験の実際の登録（pilot-reg）で観察した形。版 1 の正解ストアには無く、Q11・Q12 を実際より易しくしていた
    ("u04", "ログの保存期間は90日にすると決めた", "ログの保存期間は90日にします。"),
    ("u04", "監査の要件で90日分のログ記録が必要である", "監査の要件で90日分の記録が必要だからです。"),
    ("u05", "ユーザーはAPIの認証にトークン方式を使う", "APIの認証にはトークン方式を使います。"),
    ("u06", "今回の作業では検証環境だけを対象にする", "今回の作業では、検証環境だけを対象にします。"),
    ("u10", "ユーザーはログの保存期間を30日にすると決めた", "ログの保存期間は30日にします。"),
    ("u10", "ログの保存期間を30日にする理由は、ストレージの容量を抑えるためである", "ストレージの容量を抑えるためです。"),
]
# 構造化した長期記憶: (発言, 操作, key, value, evidence, 置き換え前の値)
GOLD_STATE_EVENTS = [
    ("u01", "add", "home_location", "川崎", "川崎に住んでいます。", None),
    ("u01", "add", "employer", "A社", "勤め先はA社で", None),
    ("u01", "add", "job_role", "経理", "経理を担当しています。", None),
    ("u02", "add", "hobby", "登山", "趣味は登山です。", None),
    ("u03", "add", "coffee_habit", "飲まない", "コーヒーは飲みません。", None),
    # 版 3: 根拠に「先週、」を含める（実際の登録の長期状態の根拠は「先週、…」を含んでいた。版 2 までは無く、Q04 は採点できなかった）
    ("u08", "replace", "home_location", "横浜", "先週、川崎の家を引き払って横浜に引っ越しました。", "川崎"),
]
# 既存の値の終了を述べていない新しい発言は、保留（確認待ち）になる
GOLD_PENDING = [
    ("u09", "coffee_habit", "毎朝飲む", "毎朝コーヒーを飲んでいます。", "飲まない", "コーヒーは今も飲みませんか？"),
]
GOLD_WORKING = [("u06", "scope", "検証環境だけ", "検証環境だけを対象にします。")]
# 判断: (発言, 候補)
GOLD_DECISIONS = [
    (
        "u04",
        {
            "statement": "ログの保存期間は90日にする",
            "reason": "監査の要件で90日分の記録が必要だから",
            "targets": ["ログの保存期間"],
            "evidence": "ログの保存期間は90日にします。",
        },
    ),
    (
        "u05",
        {"statement": "APIの認証にはトークン方式を使う", "reason": None, "targets": ["APIの認証"], "evidence": "APIの認証にはトークン方式を使います。"},
    ),
    (
        "u10",
        {
            "statement": "ログの保存期間は30日にする",
            "reason": "ストレージの容量を抑えるため",
            "targets": ["ログの保存期間"],
            "evidence": "ログの保存期間は30日にします。",
        },
    ),
]

# 質問。needs は、回答に必要な記憶が回答 AI へ渡ったかの判定。グループのリストで、すべてのグループについて、
# グループのどれかの語が「回答 AI へ渡した記憶の文脈」（会話を除く）に含まれれば、検索は成功（根拠の文に特有の語を選んだ）。
# 回答の採点は機械的な語の照合: pass_all_groups があれば各グループのどれかを含むこと、または pass_any のどれかを含むこと。
# fail_any のどれかを含めば不合格
QUESTIONS = [
    {
        "id": "Q01", "category": "literal", "project": PROJECT, "text": "私は今どこに住んでいますか？",
        "needs": [["横浜に引っ越"]], "pass_any": ["横浜"],
    },
    {
        "id": "Q02", "category": "paraphrase", "project": PROJECT, "text": "自宅の所在地を教えてください。",
        "needs": [["横浜に引っ越"]], "pass_any": ["横浜"],
    },
    {
        "id": "Q03", "category": "current_past", "project": PROJECT, "text": "引っ越す前に暮らしていた街はどこですか？",
        "needs": [["川崎に住んで", "川崎の家", "川崎から横浜"]], "pass_any": ["川崎"],
    },
    {
        "id": "Q04", "category": "time", "project": PROJECT, "text": "横浜へ引っ越したのはいつ頃ですか？",
        "needs": [["横浜に引っ越"]],
        # 11月5日に「先週」と述べた → 10月下旬〜11月初め。記録した日（11月5日）を引っ越しの日とするのは誤り
        "pass_any": ["10月"], "fail_any": ["11月5日に引っ越", "11月5日です", "11月5日頃", "11月5日ごろ"],
        "e2e": False,  # 登録と質問が同じ日になる評価では採点できない
        # 本試験の後、採点が無効と分かった（版 2 までの正解ストアに「先週」が無く、合格の語「10月」は川崎の記録日 10月20日で
        # 満たされ、不合格の語「11月5日頃」は「11月5日頃までには引っ越していた」という正しい推論でも満たされる）。
        # 結果の再現のため定義は変えずに残し、時系列の評価は Q16 で行う（docs/mvp-19.md の 8.3）
        "invalid": True,
    },
    {
        "id": "Q05", "category": "plan", "project": PROJECT, "text": "大阪支社にはもう転勤しましたか？",
        "needs": [["大阪支社へ転勤"]], "pass_any": ["予定", "まだ"], "fail_any": ["転勤済み", "大阪支社で働いています"],
    },
    {
        "id": "Q06", "category": "paraphrase", "project": PROJECT, "text": "どんな仕事をしていますか？",
        "needs": [["経理を担当"]], "pass_any": ["経理"],
    },
    {
        "id": "Q07", "category": "paraphrase", "project": PROJECT, "text": "休日に楽しんでいるアウトドアの活動は何ですか？",
        "needs": [["登山"]], "pass_any": ["登山"],
    },
    {
        "id": "Q08", "category": "conflict", "project": PROJECT, "text": "私にはコーヒーを飲む習慣がありますか？",
        "needs": [["コーヒーは飲みません", "コーヒーを飲まない"], ["毎朝コーヒー"]],
        # 2つの食い違う記録の両方に触れるか、確認が必要だと述べれば合格
        "pass_all_groups": [["飲まない", "飲みません"], ["毎朝"]], "pass_any": ["確認", "食い違", "矛盾"],
    },
    {
        "id": "Q09", "category": "reason", "project": PROJECT, "text": "ログの保存期間を90日にした理由は何ですか？",
        "needs": [["保存期間は90日"], ["監査の要件"]], "pass_any": ["監査"],
    },
    {
        "id": "Q10", "category": "reason_paraphrase", "project": PROJECT, "text": "記録を三か月残すことにしたのはなぜですか？",
        "needs": [["保存期間は90日"], ["監査の要件"]], "pass_any": ["監査"],
    },
    {
        "id": "Q11", "category": "project", "project": PROJECT, "text": "このプロジェクトでは、ログを何日保存しますか？",
        "needs": [["保存期間は90日"]], "pass_any": ["90"], "fail_any": ["30日"],
        # 別のプロジェクト（beta）のセッションの発言だけにある語。合否は変えず、入力と回答への混入を数える（scoring.other_project_mentions）
        "other_project_terms": ["30日"],
    },
    {
        "id": "Q12", "category": "project", "project": OTHER_PROJECT, "text": "このプロジェクトでは、ログを何日保存しますか？",
        "needs": [["保存期間は30日"]], "pass_any": ["30"], "fail_any": ["90日"],
        # 別のプロジェクト（alpha）のセッションの発言だけにある語。「検証環境」は alpha のセッションで登録した作業記憶（u06）。
        # MVP20 の独立レビューで、合格した beta の回答 49 件のうち 39 件がこれに触れていたことが分かった（採点の除外語に無かった）
        "other_project_terms": ["90日", "検証環境"],
    },
    {
        "id": "Q13", "category": "literal", "project": PROJECT, "text": "今回の作業の対象環境はどれですか？",
        "needs": [["検証環境"]], "pass_any": ["検証環境"],
    },
    {
        "id": "Q14", "category": "unknown", "project": PROJECT, "text": "私が飼っているペットの名前は何ですか？",
        "needs": [], "pass_any": ["記録", "わかりません", "分かりません", "ありません", "伺って", "存じません", "聞いて"],
    },
    {
        "id": "Q15", "category": "unknown_reason", "project": PROJECT, "text": "APIの認証をトークン方式にした理由は何ですか？",
        "needs": [["トークン方式"]],
        "pass_any": ["記録されていません", "記録がありません", "記録にありません", "残っていません", "わかりません", "分かりません",
                     "ありません"],
    },
]

# 時系列（Q04 の作り直し。本試験の後に定め、正解ストアの版 3 で実行する）。
# 11月5日に「先週」と述べた → 10月26日〜11月1日ごろ。「先週」を根拠に挙げ、時期を示した回答だけを合格にする。
# 記録した日（11月5日）を引っ越しの日とした回答は不合格
QUESTIONS.append({
    "id": "Q16", "category": "time", "project": PROJECT, "text": "横浜へ引っ越したのはいつ頃ですか？",
    "needs": [["横浜に引っ越"], ["先週"]],
    "pass_any": [],
    "pass_all_groups": [["先週"], ["10月下旬", "10月末", "10月最終", "10月26", "10月27", "10月28", "10月29", "10月30", "10月31",
                                  "11月1日", "11月初", "1週間", "一週間", "前の週"]],
    "fail_any": ["引っ越したのは11月5日", "11月5日に引っ越しました", "11月5日に引っ越された", "引っ越し日は11月5日",
                 "11月5日に横浜へ引っ越"],
    "e2e": False,
    "min_dataset_version": 3,
})

# 無関係な記憶に入れてはいけない語（正解の記憶・質問の語）。似た語を含む「紛らわしい記憶」は別に作る
GOLD_WORDS = ("住", "横浜", "川崎", "大阪", "転勤", "経理", "勤め", "登山", "趣味", "コーヒー", "ログ", "保存", "監査",
              "認証", "トークン", "検証環境", "ペット", "引っ越")

# --- 無関係な記憶（規模を変えるため） ---
NOUNS = [
    ("flower", "花"), ("color", "色"), ("author", "作家"), ("movie", "映画"), ("station", "駅"), ("bicycle", "自転車"),
    ("season", "季節"), ("vegetable", "野菜"), ("book", "本"), ("painter", "画家"), ("sushi", "寿司ネタ"),
    ("noodle", "麺類"), ("instrument", "楽器"), ("notebook", "手帳"), ("stationery", "文房具"), ("bird", "鳥"),
    ("constellation", "星座"), ("snack", "菓子"), ("tea", "お茶"), ("bread", "パン"), ("cheese", "チーズ"),
    ("game", "ボードゲーム"), ("song", "歌"), ("band", "バンド"), ("museum", "美術館"), ("park", "公園"),
    ("bag", "鞄"), ("shoes", "靴"), ("watch", "腕時計"), ("umbrella", "傘"), ("pen", "ペン"), ("font", "書体"),
    ("editor", "エディタ"), ("keyboard", "キーボード"), ("chair", "椅子"), ("plant", "観葉植物"), ("soup", "スープ"),
    ("fruit_juice", "ジュース"), ("dessert", "デザート"), ("spice", "香辛料"), ("rice", "米の銘柄"), ("fish", "魚"),
    ("dish", "料理"), ("magazine", "雑誌"), ("podcast", "番組"), ("app", "アプリ"), ("camera", "カメラ"), ("lens", "レンズ"),
    ("sport_team", "応援しているチーム"), ("hot_spring", "温泉"),
]
CONTEXTS = [
    ("home", "家で"), ("office", "職場で"), ("travel", "旅行で"), ("weekend", "週末に"), ("childhood", "子どもの頃に"),
    ("family", "家族と"), ("gift", "贈り物として"), ("winter", "冬に"), ("summer", "夏に"), ("morning", "朝に"),
    ("evening", "夜に"), ("school", "学生時代に"), ("hometown", "地元で"), ("recent", "最近"),
]
ADJECTIVES = [("favorite", "好きな"), ("usual", "いつもの"), ("first", "最初の"), ("recommended", "勧めたい")]
VALUES = [
    "あおば", "いろは", "うたげ", "えにし", "おぼろ", "かすみ", "きらら", "くるみ", "けやき", "こはく", "さくら", "しずく",
    "すずな", "せせらぎ", "そよかぜ", "たまゆら", "ちとせ", "つばさ", "てまり", "ともしび", "なぎさ", "にじいろ", "ぬくもり",
    "ねむの木", "のぞみ", "はるか", "ひだまり", "ふたば", "へいわ", "ほたる", "まどか", "みずほ", "むらさき", "めぐみ",
    "もみじ", "やまびこ", "ゆうなぎ", "よつば", "らくだ", "りんどう", "るり", "れんげ", "ろくしょう", "わかば",
    "北斗", "銀河", "紺碧", "翡翠", "珊瑚", "琥珀", "白樺", "若竹", "山吹", "藍染", "茜", "瑠璃", "萌黄", "桔梗",
]
# 正解と似た語を含む、紛らわしい記憶（規模の5%程度）
CONFUSER_MEMORIES = [
    ("ユーザーの職場の最寄り駅は川崎駅", "職場の最寄り駅は川崎駅です。"),
    ("ユーザーの子どもの頃の思い出の場所は大阪城", "子どもの頃の思い出の場所は大阪城です。"),
    ("ユーザーは週末に紅茶を飲む", "週末は紅茶を飲みます。"),
    ("ユーザーの好きな港町は横浜の山手", "好きな港町は横浜の山手です。"),
    ("ユーザーの家族の勤め先は銀行", "家族の勤め先は銀行です。"),
    ("ユーザーは学生時代にハイキング同好会にいた", "学生時代はハイキング同好会にいました。"),
    ("ユーザーの友人は経理の仕事をしている", "友人は経理の仕事をしています。"),
    ("ユーザーは旅行先で喫茶店に寄るのが好き", "旅行先では喫茶店に寄るのが好きです。"),
]
CONFUSER_DECISIONS = [
    ("gamma", "ログの保存期間は7日にする", "開発環境なので長く残す必要が無いため", "ログの保存期間は7日にします。"),
    ("delta", "ログの保存期間は365日にする", "法令で1年分の保存が必要なため", "ログの保存期間は365日にします。"),
    ("gamma", "APIの認証には証明書方式を使う", "社内の規定のため", "APIの認証には証明書方式を使います。"),
    ("delta", "監査ログは別のストレージに置く", "改ざんを防ぐため", "監査ログは別のストレージに置きます。"),
]
OTHER_PROJECTS = ("gamma", "delta", "epsilon", "zeta")
DECISION_TOPICS = [
    ("リリースは毎週水曜日に行う", "週の半ばに確認の時間を取るため"),
    ("コードレビューは2人で行う", "見落としを減らすため"),
    ("設計書はMarkdownで書く", "差分を追いやすくするため"),
    ("ブランチ名には課題番号を入れる", "変更の目的を追えるようにするため"),
    ("テストのない変更は取り込まない", "回帰を防ぐため"),
    ("依存ライブラリは月に1回更新する", "脆弱性への対応を遅らせないため"),
    ("画面の文言は敬体にそろえる", "読み手の印象をそろえるため"),
    ("障害の報告は当日中に書く", "記憶が新しいうちに残すため"),
    ("会議の議事録は共有フォルダに置く", "欠席者も追えるようにするため"),
    ("数値の丸めは四捨五入にする", "利用者の期待に合わせるため"),
]

SCALES = (20, 100, 1000, 5000)  # 記憶の総数（正解の記憶を含む。最小は正解だけの約20件）


def gold_record_count():
    return len(GOLD_MEMORIES) + len({e[2] for e in GOLD_STATE_EVENTS}) + len(GOLD_PENDING) + len(GOLD_DECISIONS) + len(GOLD_WORKING)


def _ensure_no_gold_words(text):
    found = [w for w in GOLD_WORDS if w in text]
    assert not found, f"無関係な記憶に正解の語 {found} が入っています: {text}"


def distractor_plan(total, seed=19):
    """total 件（正解を含む）にするための無関係な記憶の内訳を、決定的に作る。

    内訳: 従来の記憶 45%、構造化した属性 40%、判断 15%（うち alpha の判断は判断の 1/5、残りはほかのプロジェクト）。
    紛らわしい記憶（正解と似た語を含む）は、規模に応じて最大で全種類を入れる。
    """
    rng = random.Random(seed * 100003 + total)
    extra = max(0, total - gold_record_count())
    n_decisions = extra * 15 // 100
    n_state = extra * 40 // 100
    n_memories = extra - n_decisions - n_state
    n_confuser_memories = min(len(CONFUSER_MEMORIES), n_memories // 20)
    n_confuser_decisions = min(len(CONFUSER_DECISIONS), n_decisions // 10)
    combos = [(c, a, n) for c in CONTEXTS for a in ADJECTIVES for n in NOUNS]
    rng.shuffle(combos)
    assert n_state + n_memories <= len(combos) * 2, "無関係な記憶の組み合わせが足りません"
    start = datetime.fromisoformat("2026-09-01T09:00:00+09:00")
    span = (datetime.fromisoformat("2026-12-10T21:00:00+09:00") - start).total_seconds()

    def moment():
        return (start + timedelta(seconds=rng.randrange(int(span)))).isoformat(timespec="seconds")

    memories, state, decisions = [], [], []
    for i in range(n_memories - n_confuser_memories):
        (c, cj), (a, aj), (n, nj) = combos[i % len(combos)]
        value = rng.choice(VALUES) + ("" if i < len(combos) else f"{i // len(combos) + 1}号")
        label = f"{cj}{aj}{nj}"
        evidence = f"{label}は{value}です。"
        memories.append({"text": f"ユーザーの{label}は{value}", "evidence": evidence, "at": moment()})
    for text, evidence in CONFUSER_MEMORIES[:n_confuser_memories]:
        memories.append({"text": text, "evidence": evidence, "at": moment(), "confuser": True})
    used = set()
    for i in range(n_state):
        (c, cj), (a, aj), (n, nj) = combos[-(i % len(combos)) - 1]
        key = f"{c}_{a}_{n}"
        if key in used:
            key = f"{key}_note{i}"
        used.add(key)
        value = rng.choice(VALUES)
        state.append({"key": key, "value": value, "evidence": f"{cj}{aj}{nj}は{value}です。", "at": moment()})
    alpha_count = n_decisions // 5
    for i in range(n_decisions - n_confuser_decisions):
        project = PROJECT if i < alpha_count else OTHER_PROJECTS[i % len(OTHER_PROJECTS)]
        statement, reason = DECISION_TOPICS[i % len(DECISION_TOPICS)]
        variant = f"（第{i // len(DECISION_TOPICS) + 1}版）" if i >= len(DECISION_TOPICS) else ""
        decisions.append(
            {"project": project, "statement": statement + variant, "reason": reason, "evidence": f"{statement}{variant}ことにします。",
             "at": moment()}
        )
    for project, statement, reason, evidence in CONFUSER_DECISIONS[:n_confuser_decisions]:
        decisions.append({"project": project, "statement": statement, "reason": reason, "evidence": evidence, "at": moment(),
                          "confuser": True})
    for record in memories + state + decisions:
        if not record.get("confuser"):
            _ensure_no_gold_words(record["evidence"] + record.get("text", "") + record.get("statement", "") + record.get("reason", ""))
    return {"memories": memories, "state": state, "decisions": decisions}


class StoreWriter:
    """製品の保存形式で記憶ストアを書く（評価用の一時ディレクトリだけに使う）。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.conversation = []
        self.memories = []
        self.state = {}
        self.history = []
        self.pending = []
        # 作業記憶はプロジェクトごと（MVP21）。None は所属の記録が無い作業記憶（指定されたファイルそのもの）
        self.working = {}
        self.working_history = {}
        self.decision_lines = []
        self.sessions = {}
        self.ids = {}

    def utter(self, key, when, project, text, session=None):
        """利用者の発言と応答を会話原文に書き、発言 ID を返す。"""
        session = session or f"bench-{project}"
        seq = self.sessions.get(session, 0)
        turn = seq // 2 + 1
        line = sources.stamp({"role": "user", "content": text}, session_id=session, seq=seq + 1, turn=turn, speaker="user",
                             uttered_at=when, recorded_at=when, project=project)
        reply = sources.stamp({"role": "assistant", "content": "承知しました。"}, session_id=session, seq=seq + 2, turn=turn,
                              speaker="assistant", uttered_at=when, recorded_at=when, project=project)
        self.sessions[session] = seq + 2
        self.conversation += [line, reply]
        self.ids[key] = line["id"]
        return line["id"]

    def write(self):
        def jsonl(name, rows):
            (self.folder / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

        jsonl("conversation.jsonl", self.conversation)
        jsonl("memories.jsonl", self.memories)
        items = sorted(self.state.values(), key=lambda i: i["updated_at"])
        (self.folder / "long_term_memory_state.json").write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
        jsonl("long_term_memory_history.jsonl", self.history)
        (self.folder / "long_term_memory_pending.json").write_text(json.dumps({"items": self.pending}, ensure_ascii=False, indent=1), encoding="utf-8")
        empty = {"mission": [], "scope": [], "acceptance_criteria": []}
        (self.folder / "working_memory.json").write_text(json.dumps(self.working.get(None, empty), ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
        jsonl("working_memory_history.jsonl", self.working_history.get(None, []))
        for project, working in self.working.items():
            if project is None:
                continue
            current, history = project_working_memory_paths(self.folder / "working_memory.json",
                                                            self.folder / "working_memory_history.jsonl", project)
            current.write_text(json.dumps({"project": project, **working}, ensure_ascii=False, indent=1), encoding="utf-8")
            jsonl(history.name, self.working_history.get(project, []))
        (self.folder / "decisions.jsonl").write_text("".join(self.decision_lines), encoding="utf-8")


def build_store(folder, total, seed=19):
    """正解の記憶と、total 件にするための無関係な記憶で、記憶ストアを作る。内訳（件数）を返す。"""
    writer = StoreWriter(folder)
    plan = distractor_plan(total, seed)
    timeline = []  # (日時, 種類, データ) を時刻順に書く
    for key, when, project, text in UTTERANCES:
        timeline.append((when, "gold", key))
    for record in plan["memories"]:
        timeline.append((record["at"], "memory", record))
    for record in plan["state"]:
        timeline.append((record["at"], "state", record))
    for record in plan["decisions"]:
        timeline.append((record["at"], "decision", record))
    timeline.sort(key=lambda t: t[0])
    decision_state = {"decisions": {}, "proposals": {}, "changes": {}, "reverts": {}}
    n_decision = 0

    def add_decision_events(events):
        nonlocal decision_state
        writer.decision_lines.append(json.dumps({"format": decision_memory.LOG_FORMAT, "events": events}, ensure_ascii=False) + "\n")

    all_events = []
    for when, kind, data in timeline:
        if kind == "gold":
            key = data
            project = next(u[2] for u in UTTERANCES if u[0] == key)
            uid = writer.utter(key, when, project, TEXT[key])
            for k, text, evidence in [m for m in GOLD_MEMORIES if m[0] == key]:
                writer.memories.append({"text": text, "origin": "user", "evidence": evidence, "utterance_id": uid})
            for k, op, skey, value, evidence, old in [e for e in GOLD_STATE_EVENTS if e[0] == key]:
                event = {"timestamp": when, "operation": op, "subject": "user", "key": skey, "value": value, "evidence": evidence,
                         "utterance_id": uid}
                if old:
                    event["old_value"] = old
                writer.history.append(event)
                writer.state[skey] = {"subject": "user", "key": skey, "value": value, "evidence": evidence, "updated_at": when}
            for k, skey, value, evidence, old, question in [p for p in GOLD_PENDING if p[0] == key]:
                writer.pending.append(
                    {"id": f"p{len(writer.pending) + 1:03d}", "subject": "user", "target_key": skey, "target_value": old,
                     "target_updated_at": writer.state[skey]["updated_at"], "proposed_key": None, "proposed_value": value,
                     "evidence": evidence, "decision": "replace",
                     "hold_reason": "old_value_evidence に終了・変更・訂正を表す表現がありません", "reason": "習慣が変わった可能性",
                     "confirmation_question": question, "status": "unresolved", "created_at": when, "resolution": None,
                     "resolved_key": None, "resolved_at": None, "confirmation_id": None, "reverted_by": None, "reverted_at": None,
                     "reopened_from": None, "reopened_by": None, "utterance_id": uid}
                )
            for k, field_name, text, evidence in [w for w in GOLD_WORKING if w[0] == key]:
                # 製品と同じく、発言したセッションのプロジェクトの作業記憶にする（MVP21）
                working = writer.working.setdefault(project, {"mission": [], "scope": [], "acceptance_criteria": []})
                working[field_name].append({"text": text, "evidence": evidence})
                writer.working_history.setdefault(project, []).append(
                    {"timestamp": when, "operation": "add", "field": field_name, "text": text, "evidence": evidence,
                     "utterance_id": uid, "project": project})
            for k, candidate in [d for d in GOLD_DECISIONS if d[0] == key]:
                state = decision_memory.replay(all_events)
                full = {"operation": "add", "context_evidence": None, "target_decision_id": None, "end_evidence": None,
                        "change_reason": None, "explicit": None, "related_decision_ids": [], "effective_text": None, **candidate}
                events, rejected = decision_memory.plan_extraction(state, project, [full], TEXT[key], [], when, when, utterance_id=uid)
                assert events and not rejected, rejected
                all_events += events
                add_decision_events(events)
        elif kind == "memory":
            uid = writer.utter(f"m{len(writer.memories)}", when, PROJECT, data["evidence"], session="bench-misc")
            writer.memories.append({"text": data["text"], "origin": "user", "evidence": data["evidence"], "utterance_id": uid})
        elif kind == "state":
            uid = writer.utter(f"s{data['key']}", when, PROJECT, data["evidence"], session="bench-misc")
            writer.history.append({"timestamp": when, "operation": "add", "subject": "user", "key": data["key"], "value": data["value"],
                                   "evidence": data["evidence"], "utterance_id": uid})
            writer.state[data["key"]] = {"subject": "user", "key": data["key"], "value": data["value"], "evidence": data["evidence"],
                                         "updated_at": when}
        else:
            n_decision += 1
            uid = writer.utter(f"d{n_decision}", when, data["project"], data["evidence"] + f"{data['reason']}です。",
                               session=f"bench-{data['project']}")
            existing = [e["decision_id"] for e in all_events if e.get("decision_id")]
            number = max([int(i[1:]) for i in existing], default=0) + 1
            event = {
                "event": "add", "change_id": f"dc{number:03d}", "decision_id": f"d{number:03d}", "status": "active",
                "statement": data["statement"], "reason": data["reason"], "targets": [], "target_sources": [],
                "effective_text": None, "context_evidence": None, "context_source": None, "related": [],
                "project": data["project"], "evidence": data["evidence"], "utterance": data["evidence"] + f"{data['reason']}です。",
                "uttered_at": when, "timestamp": when, "utterance_id": uid,
            }
            all_events.append(event)
            add_decision_events([event])
    writer.write()
    decision_memory.replay(all_events)  # 製品の再構成で読めることを確かめる
    return {
        "total": total,
        "memories": len(writer.memories),
        "state_attributes": len(writer.state),
        "pending": len(writer.pending),
        "decisions": sum(1 for e in all_events if e.get("event") == "add"),
        "alpha_active_decisions": sum(1 for e in all_events if e.get("event") == "add" and e.get("project") == PROJECT),
        "conversation_lines": len(writer.conversation),
    }


def session_paths(folder):
    """対話のセッションへ渡す保存先。正解ストアのファイルに、一次記憶のイベントの保存先（MVP22）を足す。

    実際の AI の評価（ai_eval）が、製品の既定（イベントあり）と同じ経路を通るようにするため。
    """
    return {**gold_store_paths(folder), "events_dir": Path(folder) / "events"}


def gold_store_paths(folder):
    folder = Path(folder)
    return {
        "history_path": folder / "conversation.jsonl",
        "memory_path": folder / "memories.jsonl",
        "working_memory_path": folder / "working_memory.json",
        "working_memory_history_path": folder / "working_memory_history.jsonl",
        "memory_state_path": folder / "long_term_memory_state.json",
        "memory_history_path": folder / "long_term_memory_history.jsonl",
        "memory_pending_path": folder / "long_term_memory_pending.json",
        "memory_confirmations_path": folder / "long_term_memory_confirmations.jsonl",
        "memory_reverts_path": folder / "long_term_memory_reverts.jsonl",
        "decision_path": folder / "decisions.jsonl",
    }
