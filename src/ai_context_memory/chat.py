"""会話。現在のプロセス内の履歴はメモリ上に保持し、会話原文・長期記憶・作業記憶をファイルへ保存する。"""

import functools
import hashlib
import itertools
import json
import os
from pathlib import Path
from dataclasses import dataclass, field

from . import events as primary
from .confirmation import (
    CONFIRMATION_ID_PATTERN,
    EVENT_APPLIED,
    EVENT_APPROVAL,
    EVENT_CANCELLED,
    EVENT_COMMIT,
    EVENT_EXPIRED,
    EVENT_FAILED,
    EVENT_JUDGED,
    EVENT_PREPARED,
    EVENT_PRESENTED,
    NEW_STATEMENT_WITHDRAWN,
    OUTCOME_COEXIST,
    OUTCOME_NOT_AN_ANSWER,
    OUTCOME_REPLACE,
    OUTCOME_UNRESOLVED,
    PENDING_ID_PATTERN,
    ConfirmationError,
    append_confirmation,
    approval_prompt,
    approves,
    choose_question,
    complete_plan,
    confirmation_ids,
    events_of,
    judgment_problem,
    load_confirmations,
    next_confirmation_id,
    parse_judgment,
    plan_resolution,
    presentation,
    progress,
    reconcile,
    resolution_problem,
    retry_notes,
    snapshot,
    with_code,
)
from . import decisions as decision_memory
from .decisions import DecisionError
from .history import HistoryError, append_history, load_history
from .llm import LLMError, format_attribute_list
from . import sources
from .memory import (
    ORIGIN_USER,
    MemoryStoreError,
    append_memories,
    load_memories,
    SCOPE_GLOBAL,
    SCOPE_INVALID,
    SCOPE_UNKNOWN,
    SCOPE_UNVERIFIED,
    memory_scope,
    own_scope,
    parse_candidates,
    rejection_reason,
    scope_label,
    scope_visible,
)
from .revert import (
    RevertError,
    append_revert,
    complete_revert,
    load_reverts,
    next_revert_id,
    plan_revert,
    reconcile_revert,
    revert_candidates,
    revert_events_of,
    revert_ids,
    revert_progress,
    revert_prompt,
)
from .search import (
    HISTORY_SEARCH_KEYS,
    MAX_ATTRIBUTE_HISTORY_EVENTS,
    MAX_ATTRIBUTES,
    MAX_CATALOG_ATTRIBUTES,
    MAX_HISTORY_ATTRIBUTES,
    MAX_ROUNDS,
    MEMORY_HISTORY_SEARCH_KEYS,
    MEMORY_SEARCH_KEYS,
    PENDING_SEARCH_KEYS,
    STATE_SEARCH_KEYS,
    SearchPlanError,
    matching_records,
    normalize,
    parse_plan,
    rank_memory_history,
    search_memories,
    search_memory_pending,
    search_memory_state,
    search_working_memory_history,
)
from .structured_memory import (
    COVERAGE_COMPLETE,
    COVERAGE_UNAVAILABLE,
    EXTRACTION_MAX_VALUE_ATTRIBUTES,
    OP_ADD,
    OP_PENDING,
    OP_REPLACE,
    PENDING_STATUS_DISMISSED,
    PENDING_STATUS_UNRESOLVED,
    PartialWriteError,
    StructuredMemoryError,
    add_pending,
    append_memory_history,
    attribute_catalog,
    attribute_history,
    attribute_of,
    extraction_view,
    load_memory_history,
    load_memory_pending,
    load_memory_state,
    find_item,
    parse_extraction,
    pending_attributes,
    related_memory_pending,
    related_memory_state,
    resolve_attribute,
    save_memory_pending,
    save_memory_state,
    timestamp_now,
)
from .structured_memory import apply_candidates as apply_structured_candidates
from .working_memory import (
    WorkingMemoryError,
    append_working_memory_history,
    count_items,
    project_working_memory_paths,
    apply_candidates,
    empty_working_memory,
    load_working_memory,
    load_working_memory_history,
    save_working_memory,
)
from .working_memory import parse_candidates as parse_working_memory_candidates


@dataclass
class Retrieval:
    """1ターン分の検索結果。検索ログは、検索を実行した回ごとの (検索語のリスト, ヒット件数)。"""

    memories: list = field(default_factory=list)  # ヒットした従来の長期記憶
    memory_state: list = field(default_factory=list)  # ヒットした構造化した長期記憶の現在値
    search_log: list = field(default_factory=list)  # 長期記憶の検索ログ。件数は上の2つの合計
    memory_history_events: list = field(default_factory=list)  # 属性ごとの長期記憶の変更履歴（属性の順、属性内は古い順）
    memory_history_log: list = field(default_factory=list)  # 検索しなかったターンは空。件数はヒットしたイベント数
    # 変更履歴を渡した属性と、それぞれ全件を渡したか。変更履歴を検索しなかったターンは None
    # {"attributes": [{"subject", "key", "shown", "total"}, ...], "omitted_attributes": 変更履歴を渡さなかった属性の数}
    memory_history_scope: dict = None
    memory_pending: list = field(default_factory=list)  # 回答に渡す構造化した長期記憶の保留（保存順）
    memory_pending_log: list = field(default_factory=list)  # 保留を検索しなかったターンは空
    history_events: list = field(default_factory=list)  # ヒットした作業記憶の変更履歴（古い順）
    history_log: list = field(default_factory=list)  # 検索しなかったターンは空。読み込めなかったときの件数は None
    warnings: list = field(default_factory=list)
    # 検索プランナーへ渡した属性一覧。{"attributes", "total", "provided", "limit", "chars"}
    # provided が偽なら、上限を超えたため一覧を渡さず、検索語だけで属性を探した（chars はそのとき渡したブロックの文字数）
    attribute_list: dict = None
    selected_attributes: list = field(default_factory=list)  # 属性一覧から選ばれ、一覧と完全一致した属性
    rejected_attributes: list = field(default_factory=list)  # 一覧と一致しなかった選択の (識別子, 理由)
    ignored_attributes: list = field(default_factory=list)  # 使わなかった選択（不要という判断と一緒に返された、上限超えなど）
    auto_history_attributes: list = field(default_factory=list)  # R4 で、プランナーの判断によらず変更履歴を渡した属性
    # MVP15: 最後に使った長期記憶の検索語が、現在値か保留に一致した属性（一致の順）。抽出AIへ値を渡す属性の候補
    query_attributes: list = field(default_factory=list)
    status: dict = None  # 回答AIへ渡す検索の状態（llm.format_retrieval_status）。検索を始めていなければ None
    # MVP16: 回答AIへ渡す現在のプロジェクトの判断（ChatSession.decision_context）。判断の記憶を使わないセッションでは None
    decisions: dict = None
    # MVP20: 従来の記憶の検索の範囲（件数）。{"project", "searched", "other_projects", "unknown", "shared",
    # "excluded_unknown", "unverified", "invalid"}。
    # other_projects は、別のプロジェクト（未指定のセッションのものを含む）の記憶で、検索の対象にしなかった件数。
    # unknown は検索の対象にした「不明」の記憶、excluded_unknown は対象にしなかった「不明」の記憶、
    # unverified は出典を確かめられない記憶、invalid は範囲の項目が不正な記憶（どちらも対象にしない）
    memory_scope: dict = None


@dataclass
class DecisionResult:
    """判断の確認・取り消しで、y/N の入力を1つ受け取った結果。status は ConfirmationResult と同じ値を使う。"""

    status: str  # applied / declined / rejected / failed
    # confirm / revert / reject（確認待ちの判断の却下）/ dismiss（長期状態の保留の却下）。
    # MVP23: approve（会話の候補の承認）/ disapprove（候補を「承認しない」）/ restore（その取り消し）/ purpose（当初の目的の登録）
    kind: str
    target_id: str  # 確認待ちの ID（dp…）、取り消す登録・変更の ID（dc…）、却下する保留の ID（p…）、候補の ID、確認の記録の ID（rv…）
    reason: str = None  # 実行しなかった理由
    event: dict = None  # 追記したイベント。disapprove・restore では、置いた確認の記録
    warnings: list = field(default_factory=list)
    events: list = field(default_factory=list)  # approve・purpose で、判断のログに書いたイベントの全部


# 保留の確認の1ステップの結果（ConfirmationResult.status）
CONFIRMATION_APPLIED = "applied"  # 共存・置換を実行した
CONFIRMATION_AWAITING_APPROVAL = "awaiting_approval"  # 置換の実行前の y/N を待っている
CONFIRMATION_DECLINED = "declined"  # 置換を承認されなかった
CONFIRMATION_KEPT = "kept"  # 判断は unresolved。保留のまま
CONFIRMATION_NOT_AN_ANSWER = "not_an_answer"  # 確認を閉じ、入力を通常の会話として扱う
CONFIRMATION_REJECTED = "rejected"  # AIの判断・状態が検証を通らなかった。保留のまま
CONFIRMATION_FAILED = "failed"  # 呼び出し・保存の失敗。保留のまま（状態を変えていない）


@dataclass
class ConfirmationResult:
    """保留の確認で、回答または承認を1つ受け取った結果。"""

    status: str
    confirmation_id: str
    pending_id: str
    reason: str = None  # 保留のままにした理由
    plan: dict = None  # 実行した（または承認を待っている）変更計画
    approval_prompt: str = None  # status が awaiting_approval のときに表示する確認
    withdrawn: bool = False  # AIが、新しい発言を取り消す回答と判断した（撤回は MVP10 では扱わない）
    warnings: list = field(default_factory=list)


DECISION_KIND_LABELS = {"confirm": "判断の確認", "revert": "判断の取り消し", "reject": "判断の却下", "dismiss": "保留の却下",
                        "approve": "候補の承認", "disapprove": "「承認しない」の記録", "restore": "「承認しない」の取り消し", "purpose": "当初の目的の登録"}
REVIEW_KINDS = ("approve", "disapprove", "restore", "purpose")  # 会話の候補を人が確かめる操作（approval.py）。desk のあるセッションだけ
# 旧版のコードで読めなくなる変更は、適用する前に示す（その記憶ストアで最初の却下のときだけ）
REJECT_COMPAT_NOTICE = (
    "［互換性］この却下を記録すると、MVP21 以前のコードでは、この判断の記録を読めなくなります"
    "（読み取り連携 acm-context を含みます。黙って誤るのではなく、読み込みの失敗になります）"
)
DISMISS_COMPAT_NOTICE = (
    "［互換性］この却下を記録すると、MVP21 以前のコードでは、長期状態の保留のファイルを読めなくなります"
    "（対話の起動が失敗になります）"
)
# 一次記憶のイベントと、従来のファイルへの写しの対応（写しの名前 → 表示名）
# 完全性を確かめられない層が、どの確定を止めるか（state: 長期状態・保留・確認・取り消し。decisions: 判断）。
# 会話原文は原始記録なので、両方を止める。従来の記憶・作業記憶は、長期状態・判断の確定には関わらないので、
# その層そのものへの保存（memories: 従来の記憶の追加。working_memory: 作業記憶の更新）だけを止める
LAYER_BLOCKS = {"conversation": ("state", "decisions"), "decisions": ("decisions",), "confirmations": ("state",),
                "reverts": ("state",), "pending": ("state",), "memory_state": ("state",), "memory_history": ("state",),
                "memories": ("memories",), "working_memory": ("working_memory",),
                "working_memory_history": ("working_memory",)}
def mirror_interrupted(label):
    """一次記憶のイベントを書いた後、写し（label）へ書き終える前に中断されたときの、書き込みの停止の理由。

    写しへの書き込みの失敗と同じに扱う：このセッションでは、その写しの続きを書かない（書くと、写しの途中に欠けができる）。
    原始記録は変えず、次の起動時に、末尾に続く記録として補う。
    """
    return (f"{label}へ写す前に中断されました（一次記憶には記録済みで、次の起動時に補います。続きを書くと写しの途中に欠けが"
            "できるため、このセッションでは書きません）")


# 完全性を確かめられない層は、回答 AI・検索計画・抽出の入力に使わない（ChatSession.withheld）。回答 AI へ伝える状態の名前
WITHHELD_STATES ={primary.CHECK_UNREADABLE: "unreadable", primary.CHECK_LOST: "missing_or_truncated",
                   primary.CHECK_CHANGED: "content_changed", primary.CHECK_UNRECORDED: "changed_after_last_verified_end"}
WITHHELD_INCOMPLETE = "records_missing"  # 一次記憶のイベントにある記録が、このファイルに無い（補えなかった）
WITHHELD_UNBOUND = "location_not_verified"  # 保存先との対応を確かめられない（bind-mirrors の対象）
WITHHELD_ORDER = ("conversation", "memories", "working_memory", "working_memory_history", "memory_state",
                  "memory_history", "pending", "confirmations", "reverts", "decisions")
# 検索の対象の層（これらが使えないときは、「検索できる記憶が保存されていない」とは伝えない）
SEARCHED_LAYERS = ("memories", "working_memory_history", "memory_state", "memory_history", "pending", "decisions")
STATUS_SCOPE_LAYERS = {"state": "memory_state", "pending": "pending", "history": "memory_history",
                       "memories": "memories", "working_memory_history": "working_memory_history"}
MIRROR_LABELS = {"conversation": "会話原文", "confirmations": "確認ログ", "reverts": "取り消しログ",
                 "decisions": "判断の記憶", "pending": "長期保留"}


_mirror_name = primary.mirror_name


def _staged(stage):
    """抽出の段階の結果（done / failed / skipped）を、一次記憶に処理の記録として残す（MVP22。イベントを使うセッションだけ）。

    段階の中で失敗・見送りを決めた箇所は self._stage_failure に結果を入れる。再処理はしない（検出のための記録）。
    """
    def wrap(method):
        @functools.wraps(method)
        def inner(self, *args, **kwargs):
            self._stage_failure = None
            try:
                result = method(self, *args, **kwargs)
            except BaseException:
                self._stage(stage, primary.OUTCOME_FAILED)
                raise
            self._stage(stage, self._stage_failure or primary.OUTCOME_DONE, outputs=len(result[0]))
            return result
        return inner
    return wrap


@dataclass
class RevertResult:
    """確定の取り消しで、y/N の入力を1つ受け取った結果。status は ConfirmationResult と同じ値
    （applied / declined / rejected / failed）を使う。"""

    status: str
    revert_id: str
    confirmation_id: str  # 取り消す確認
    reason: str = None  # 取り消さなかった理由
    plan: dict = None  # 実行した取り消しの計画
    warnings: list = field(default_factory=list)


class ChatSession:
    def __init__(
        self,
        llm,
        history_path=None,
        memory_path=None,
        working_memory_path=None,
        working_memory_history_path=None,
        memory_state_path=None,
        memory_history_path=None,
        memory_pending_path=None,
        memory_confirmations_path=None,
        memory_reverts_path=None,
        decision_path=None,
        project=None,
        include_unknown_memories=False,
        member_id=None,
        events_dir=None,
        read_only=False,
    ):
        """history_path へは会話原文を追記するだけで、読み戻さない。

        events_dir（MVP22）を渡すと、発言・確認・承認・却下・取り消し・判断の登録を、一次記憶の共通イベント
        （events.py。セッションごとの追記だけのファイル）として先に書き、従来のファイルへは写しとして書く。
        原始記録の正本はイベントで、写しを書く前に止まった記録は、次の起動で写しへ補う。食い違いを直せないときは、
        その層の書き込みを止める（誤った現在値を基に確定しない）。渡さなければ、これまでどおり従来のファイルだけを使う
        （このときは、確認待ちの却下 /reject は使えない）。

        memory_path を渡すと、保存済みの長期記憶を検索対象として読み込む。
        working_memory_path を渡すと、保存済みの作業記憶を読み込み、毎回LLMへ渡す。
        working_memory_history_path へは作業記憶の変更履歴を追記し、検索が必要なターンで読み込む。
        memory_state_path を渡すと、構造化した長期記憶の現在値を検索対象として読み込む。
        memory_history_path へはその変更履歴を追記し、検索が必要なターンで読み込む。
        memory_pending_path を渡すと、構造化した長期記憶の保留を読み込み、現在値と同じ検索で取得する。
        memory_confirmations_path を渡すと、保留の確認（/confirm）を使えるようにし、確認ログを読み込む。
        変更計画を書いたまま結果が書かれていない確認があれば、会話を始める前にここで片付ける
        （片付けられなければ ConfirmationError で起動を止める）。
        memory_reverts_path を渡すと、確定の取り消し（/revert）を使えるようにし、取り消しログを読み込む。
        確認と同じく、変更計画を書いたまま結果が書かれていない取り消しを、会話を始める前に片付ける
        （片付けられなければ RevertError で起動を止める）。
        decision_path を渡すと、判断の記憶（MVP16）を使う。project は、判断を記録・参照するプロジェクトの名前で、
        呼び出し側（CLI では環境変数 ACM_PROJECT）が決める。None はプロジェクト未指定で、未指定の判断だけを扱う。
        判断の記憶を読み込めなくても起動は止めず、そのセッションでは判断を書き込まない（decision_problem）。
        include_unknown_memories が真なら、プロジェクトを指定したセッションでも、プロジェクトの記録が無い従来の記憶
        （MVP18 までの記憶）を検索の対象にする（利用者が明示したときだけ。CLI では環境変数 ACM_INCLUDE_UNKNOWN_MEMORIES）。
        member_id（MVP21）は、このセッションの記録を作るメンバーの ID（CLI では環境変数 ACM_MEMBER_ID。未設定は None）。
        会話原文の新しい行に記録する。記憶の所属（どのメンバーの記録か）は、根拠の発言 ID からこの項目をたどって決める。
        作業記憶（MVP21）：project を指定したセッションでは、working_memory_path / working_memory_history_path から決まる
        プロジェクトごとのファイル（working_memory.project_paths）を読み書きし、指定したファイル自体（所属の記録が無い作業記憶）は
        読み書きしない。未指定のセッションは、これまでどおり指定したファイルを使う。

        read_only が真なら、何も書かない（点検・修復の計画用）：判断のログの末尾の退避、異常終了したセッションの終了の印、
        台帳への追記、写しへの補完、途中で止まった確認・取り消しの片付けを行わず、記憶ストアの識別（store.json）も作らない。
        このときは、会話・確定に使わない（一次記憶のイベントを書けない）。

        このクラスはファイルの排他を取らない。同じファイルへ書き込む ChatSession を複数のプロセスで同時に使わないこと
        （対話の CLI は起動時に locking.WriterLock を取る。判断 d007）。
        """
        self.llm = llm
        self.history_path = history_path
        self.memory_path = memory_path
        # MVP21: プロジェクトを指定したセッションの作業記憶は、プロジェクトごとのファイルにする（別のプロジェクトの作業記憶を
        # 読まない・書かない）。所属の記録が無い作業記憶（指定したファイル。MVP20 までの作業記憶）は、件数だけを示して使わない
        self.unscoped_working_memory_path = None
        if project is not None and working_memory_path:
            self.unscoped_working_memory_path = working_memory_path
            working_memory_path, project_history_path = project_working_memory_paths(
                working_memory_path, working_memory_history_path, project
            )
            working_memory_history_path = project_history_path
        self.working_memory_path = working_memory_path
        self.working_memory_history_path = working_memory_history_path
        # 今回の起動からの会話だけ。再起動前の会話はここへ戻さない
        self.messages = []
        self.project = project
        self.include_unknown_memories = include_unknown_memories
        self.member_id = member_id
        # 出典（会話原文）を読めず、utterance_id だけの記憶のプロジェクトを確かめられなかった理由（読めたら None）
        self.memory_source_problem = None
        # 従来の記憶（3項目）と、それぞれのプロジェクトの範囲（MVP20。memory.memory_scope）。検索は範囲で絞る
        # 完全性を確かめられず、AI への入力に使わない層（層の種類 → 回答 AI へ伝える状態の名前。WITHHELD_*）
        self.withheld = {}
        self.mirror_incomplete = set()  # 一次記憶のイベントにある記録が無く、補えなかった写し
        self.memories = []
        self.memory_scopes = []
        if memory_path:
            self._load_memories(memory_path, history_path)
        self.working_memory = (
            load_working_memory(working_memory_path, project=project)
            if working_memory_path
            else empty_working_memory()
        )
        # 使わなかった、所属の記録が無い作業記憶の件数（読めなければ None と理由）
        self.unscoped_working_memory_count = 0
        self.unscoped_working_memory_problem = None
        if self.unscoped_working_memory_path:
            try:
                self.unscoped_working_memory_count = count_items(load_working_memory(self.unscoped_working_memory_path))
            except WorkingMemoryError as e:
                self.unscoped_working_memory_count = None
                self.unscoped_working_memory_problem = str(e)
        self.memory_state_path = memory_state_path
        self.memory_history_path = memory_history_path
        self.memory_state = load_memory_state(memory_state_path) if memory_state_path else []
        self.memory_pending_path = memory_pending_path
        self.memory_pending = load_memory_pending(memory_pending_path) if memory_pending_path else []
        self.memory_confirmations_path = memory_confirmations_path
        self.confirmations = load_confirmations(memory_confirmations_path) if memory_confirmations_path else []
        # 確認の途中の状態はプロセス内だけに持ち、保存しない（再起動を挟んだ回答・承認を受け付けないため）
        self.prepared_confirmation = None  # 質問を決めて prepared を書き、出力の成功を待っている
        self.active_confirmation = None  # 質問の出力処理が正常に終わり、回答を待っている
        self.awaiting_approval = None  # 置換の実行前の y/N を待っている
        self.memory_reverts_path = memory_reverts_path
        self.reverts = load_reverts(memory_reverts_path) if memory_reverts_path else []
        # 取り消しの途中の状態も、確認と同じくプロセス内だけに持つ
        self.prepared_revert = None  # 変更内容を決めて prepared を書き、出力の成功を待っている
        self.awaiting_revert = None  # 変更内容の出力処理が正常に終わり、y/N を待っている
        # MVP23: 会話の候補を人が確かめる操作の窓口（approval.Desk）。確認専用の起動だけが渡す。無ければ、候補の承認はできない
        self.desk = None
        # MVP23: 承認の確認コード（confirmation.Codes）。端末から使う起動だけが渡す。無ければ（パイプなどで渡した入力）、承認は y で答える
        self.codes = None
        # 反映の途中で失敗して復旧できなかったときの理由。設定されている間は長期状態を書き換えない
        self.write_blocked = None
        self.turn = 0  # 入力のターンの番号（AI呼び出しの記録に付ける）
        self.turn_started_at = None  # 現在の入力を受け付けた日時（判断の記憶の発言日時）
        # MVP19: 会話原文の出典の項目（sources.py）。セッション ID は起動ごとに作り、行には通し番号を付ける
        self.session_id = sources.new_session_id()
        self.conversation_seq = 0  # 会話原文へ書こうとした行の通し番号（書けなかった行の番号は欠番になる）
        self.input_received_at = None  # 現在の入力を受け付けた日時（会話原文の発言日時）
        # このターンで会話原文へ保存できた利用者の発言の ID。記憶の根拠として記録する（保存できていなければ None）
        self.current_utterance_id = None
        self.decision_path = decision_path
        self.decision_problem = None  # 判断の記憶を読み込めなかった理由（読み込めたら None）
        self.decision_write_blocked = None  # 判断の記憶の追記が途中で失敗し、取り除けなかったときの理由
        self.memory_write_blocked = None  # 従来の記憶の完全性を確かめられないときの理由（その層への保存だけを止める）
        self.working_memory_write_blocked = None  # 作業記憶（現在値・変更履歴）の完全性を確かめられないときの理由
        self.prepared_decision = None  # 判断の確認・取り消しの内容を決め、出力の成功を待っている
        self.awaiting_decision = None  # 判断の確認・取り消しの y/N を待っている
        self.decision_incomplete = None  # 判断の記憶の末尾に、書き込み途中の記録が残っている（書き込みを止める）
        self.last_extraction_view = None  # 直近の update_memory_state で抽出AIへ渡した範囲（structured_memory.extraction_view）
        self.startup_messages = []
        # MVP22: 一次記憶のイベント
        self.events_dir = events_dir
        self.event_store = None
        self.event_log = None  # このセッションのイベントの書き手（events.SessionLog）
        self.event_problems = []  # 起動時に見つけた、イベントの不整合（鎖・台帳）
        self.unprocessed = []  # 抽出の完了の記録が無い発言（検出だけ。再処理はしない）
        self.current_event_id = None  # このターンの利用者の発言の、一次記憶のイベントの ID
        self._stage_failure = None
        self._conversation_cache = None
        self.unrecorded = {}  # 一次記憶のイベントに記録の無い行の件数（写しの種類 → 件数）
        self.mirror_gaps = {}  # 写しの途中の欠落（repair-mirrors で修復できるもの）
        self.unbound_mirror_events = {}
        self.unbound_mirrors = {}  # 写し先との対応を確かめられないセッション（bind-mirrors の対象）
        self.read_only = read_only
        self.pending_recovery = {}  # read_only で行わなかった起動時の復旧（sessions・ledger・roll_forward の件数）
        self.event_notices = []  # 不整合は見つからないが、正常だとは確かめられない点（書き込み途中の断片など）
        self.layer_checks = {}  # 各記憶層を、完全性の基準と照らした結果
        self.layer_problems = {}  # 完全性を確かめられない層（欠落・書き換え・読めない）
        self.layer_notes = {}  # イベントに記録の無い追記・変更など（開始の記録に残す）
        self.open_repairs = []  # 開始の記録だけがある写しの修復
        self._anchors = {}
        self._ordered_events = []
        # 記憶ストアのセッション（不整合のあるものを含む。セッションの順）と、それぞれが書きえた層（events.session_writer）。
        # 完全性の基準の照合で、基準の後に、その層を書きえたセッションがあるかを、層ごとに決める
        self._writers = []
        self._interruption_announced = False
        self._conversation_backlog = []  # 一次記憶には書けたが、会話原文へ写せなかった行（次に書くときに、先に写す）
        # 会話原文へ書いている途中で中断され、書けたかどうかが分からないため、このセッションでは会話原文へ写さない理由
        self._conversation_mirror_stopped = None
        self._mirror_stop_announced = False
        self._own_utterances = {}  # このセッションで書いた発言 ID → プロジェクト（保留の所属を、読み直さずに決める）
        if decision_path:
            # 前回の書き込み途中で止まった末尾（改行の無い最後の部分）は適用せず、別のファイルへ退避して取り除く
            try:
                aside = None if read_only else decision_memory.repair_incomplete_tail(
                    decision_path, timestamp_now().replace(":", "").replace("+", "_")
                )
            except DecisionError as e:
                self.startup_messages.append(f"判断の記憶: {e}")
            else:
                if aside:
                    self.startup_messages.append(
                        f"判断の記憶の末尾に、書き込みが完了していない記録がありました。適用せず {aside} に退避しました"
                    )
            self._decision_state()
        if events_dir:
            self._open_events()
        # 食い違いで長期状態の書き込みを止めているときは、途中で止まった確認・取り消しの続きも実行しない
        if read_only:
            return
        if memory_confirmations_path and memory_state_path and memory_pending_path and not self.write_blocked:
            self._recover_confirmations()
        if self._revert_ready() and not self.write_blocked:
            self._recover_reverts()

    # --- 一次記憶のイベント（MVP22） ---

    def _enabled_stages(self):
        stages = [primary.STAGE_ANSWER]
        if self.memory_path:
            stages.append(primary.STAGE_MEMORIES)
        if self.memory_state_path:
            stages.append(primary.STAGE_MEMORY_STATE)
        if self.decision_path:
            stages.append(primary.STAGE_DECISIONS)
        if self.working_memory_path:
            stages.append(primary.STAGE_WORKING_MEMORY)
        return stages

    def _mirror_targets(self):
        return {"conversation": self.history_path, "confirmations": self.memory_confirmations_path,
                "reverts": self.memory_reverts_path, "decisions": self.decision_path, "pending": self.memory_pending_path}

    def _layer_paths(self):
        """完全性の基準を記録する層（events.LAYER_LOGS・LAYER_VALUES）と、そのファイル。

        プロジェクトごとの作業記憶は、層の名前にプロジェクトを付けて区別する（別のプロジェクトのファイルと照らさない）。
        """
        suffix = f":{self.project}" if self.unscoped_working_memory_path else ""
        return {
            "conversation": self.history_path, "memories": self.memory_path,
            "working_memory" + suffix: self.working_memory_path,
            "working_memory_history" + suffix: self.working_memory_history_path,
            "memory_state": self.memory_state_path, "memory_history": self.memory_history_path,
            "pending": self.memory_pending_path, "confirmations": self.memory_confirmations_path,
            "reverts": self.memory_reverts_path, "decisions": self.decision_path,
        }

    def _mirror_fingerprints(self):
        """写しを書く従来のファイルの置き場所の指紋（パスそのものは記録しない）。(相対の指紋, 絶対パスの指紋) を返す。

        指紋は、**イベントのディレクトリから見た相対の位置**で決める（記憶ストアのディレクトリごと、別の場所・別の端末・別の OS へ
        移行・復元・複製しても変わらない。大文字小文字の違いと区切り文字の違いは無視する）。絶対パスの指紋は、相対の指紋を
        記録する前に書かれたセッションを読むためだけに使う。
        相対の位置を変えた（保存先の構成を変えた）ときは、対応を自動では決めない。利用者が bind-mirrors で明示して対応付ける。
        """
        seed = self.event_store["legacy_origin_id"]
        base = os.path.abspath(self.events_dir)
        relative, absolute = {}, {}
        for name, path in self._mirror_targets().items():
            if not path:
                continue
            full = os.path.abspath(path)
            try:
                location = os.path.relpath(full, base)
            except ValueError:  # Windows で、別のドライブにある
                location = full
            location = location.replace("\\", "/").casefold()
            relative[name] = primary.sha256_text(primary.canonical([seed, name, "relative", location]))[:16]
            absolute[name] = primary.sha256_text(primary.canonical([seed, name, os.path.normcase(full)]))[:16]
        return relative, absolute

    def _conversation_log(self):
        if self._conversation_cache is None and self.history_path:
            self._conversation_cache = sources.read_conversation(self.history_path)
        return self._conversation_cache

    def _mirror_states(self):
        """従来のファイル（写し）を、状態を区別して読む（何も書かない）。写しの種類 → dict。

        state（events.STATE_*。設定していなければ None）、entries（[(event_id か None, セッション)]。ファイルの順）、
        broken（読めない行のうち、書き込み途中の形でもない行の行番号）、duplicates（2回以上現れるイベントの ID・発言 ID）、error。
        **読めないファイル・読めない行を、記録が無いことにしない**（呼び出し側は、state と broken を確かめてから entries を使う）。
        """
        states = {}
        targets = self._mirror_targets()
        for name in MIRROR_LABELS:
            path = targets.get(name)
            info = {"state": None, "entries": [], "broken": [], "duplicates": [], "error": None}
            states[name] = info
            if not path:
                continue
            if name == "pending":
                info["state"], _, info["error"] = primary.read_raw(path)
                info["entries"] = [(p.get("dismissal_event_id"), p.get("dismissal_event_session"))
                                   for p in self.memory_pending if p.get("dismissal_event_id")]
                seen = {}
                for event_id, _ in info["entries"]:
                    if event_id:
                        seen[event_id] = seen.get(event_id, 0) + 1
                info["duplicates"] += sorted(k for k, v in seen.items() if v > 1)
            else:
                states[name] = self._mirror_rows(name, primary.read_jsonl_rows(path))
        return states

    @staticmethod
    def _mirror_rows(name, read):
        """写しのファイルの行（events.read_jsonl_rows / parse_jsonl_rows の結果）から、_mirror_states の1件を作る。"""
        info = {"state": read["state"], "entries": [], "broken": read["broken"], "duplicates": [], "error": read["error"]}
        session_key = "session_id" if name == "conversation" else "event_session"
        info["entries"] = [(row.get("event_id") if isinstance(row.get("event_id"), str) else None,
                            row.get(session_key)) for _, row in read["rows"]]
        if name == "conversation":
            seen = {}
            for _, row in read["rows"]:
                if isinstance(row.get("id"), str):
                    seen[row["id"]] = seen.get(row["id"], 0) + 1
            info["duplicates"] += sorted(k for k, v in seen.items() if v > 1)
        seen = {}
        for event_id, _ in info["entries"]:
            if event_id:
                seen[event_id] = seen.get(event_id, 0) + 1
        info["duplicates"] += sorted(k for k, v in seen.items() if v > 1)
        return info

    @staticmethod
    def _with_mirror_problems(check, mirror):
        """基準との照合で問題が無くても、写しの読み取りで分かる問題（基準の後ろにある、読めない行・重複）があれば、書き換えにする。"""
        if check["status"] in primary.CHECK_PROBLEMS or mirror is None:
            return check
        if mirror["broken"]:
            numbers = ", ".join(map(str, mirror["broken"][:5]))
            return {**check, "status": primary.CHECK_CHANGED,
                    "detail": f"読めない行があります（{numbers} 行目{' ほか' if len(mirror['broken']) > 5 else ''}。"
                              "書き込み途中の形ではありません。破損の可能性）"}
        if mirror["duplicates"]:
            return {**check, "status": primary.CHECK_CHANGED,
                    "detail": f"同じ ID の記録が重複しています（{len(mirror['duplicates'])} 個の ID。例: {mirror['duplicates'][0]}）"}
        return check

    def _judge_layer(self, name, content):
        """修復後の内容（バイト列）を、起動時と同じ通常の照合にかける（events.check_layer の通常の照合と、写しの読み取りで分かる
        問題）。照らすのは、最後に確かめた基準（問題のある状態で記録された項目を除く）。何も書かない。"""
        check = primary.check_layer(name, primary.good_anchors(self._anchors.get(name)), content=content,
                                    writers=self._writers)
        if name in MIRROR_LABELS and name != "pending":
            check = self._with_mirror_problems(check, self._mirror_rows(name, primary.parse_jsonl_rows(content)))
        return check

    def _open_events(self):
        """イベントの保存先を開く。前回までのセッションを点検し、異常終了を閉じ、写し・各記憶層との食い違いを確かめる。

        原始記録は書き換えない：終了の記録が無いセッションには、終了の印（session.recovered）を追記するだけ。
        store.json を読めない・知らない機能があるとき、store.json が無いのに記録があるときは EventError（起動しない）。
        利用者の承知の記録（acm-events ack）は、点検にも確定の停止にも影響しない（承知は、直ったことではない）。
        read_only のときは、何も書かない（終了の印・台帳・写しへの補完を行わず、行うはずだった件数を pending_recovery に残す）。
        """
        states = self._mirror_states()
        rows = {name: [(e, s) for e, s in info["entries"] if e] for name, info in states.items()}
        self.unrecorded = {}
        for name, info in states.items():
            first = next((i for i, (event_id, _) in enumerate(info["entries"]) if event_id), None)
            count = 0 if first is None else sum(1 for event_id, _ in info["entries"][first:] if not event_id)
            if count and name != "pending":
                self.unrecorded[name] = count
        has_records = any(rows.values())
        if self.read_only:
            store = primary.load_store(self.events_dir)
            if store is None:
                primary.ensure_store_absent(self.events_dir, has_records)
                return  # イベントをまだ使っていない記憶ストア（作らない）
        else:
            store = primary.ensure_store(self.events_dir, has_records=has_records)
        self.event_store = store
        for name in primary.unknown_origins(self.events_dir, store):
            self.event_problems.append({
                "kind": "unknown_origin", "session_id": None, "origin_id": name,
                "detail": "store.json に無い記憶ストアの記録のフォルダがあります"})
        ordered = []
        damaged = []  # 不整合のあるセッションの、読めたイベント（あることの確認にだけ使う。写しへ補う元にはしない）
        pending = self.pending_recovery
        for origin_id in primary.store_origins(store):
            scan = primary.scan_origin(self.events_dir, origin_id)
            if scan.ledger_torn:
                # 台帳への追記の途中で止まった行。台帳からしか分からない情報を持っていなかったと確かめられるときだけ、宣言する
                refused = primary.recover_ledger(self.events_dir, origin_id, scan, recovered_by=self.session_id,
                                                 dry_run=self.read_only)
                if refused:
                    self.event_problems += [{"kind": "ledger", "session_id": None, "detail": r} for r in refused]
                elif self.read_only:
                    pending["ledger"] = pending.get("ledger", 0) + len(scan.ledger_torn)
                else:
                    self.startup_messages.append(
                        f"台帳（{origin_id}）に、書き込みの途中で止まった行が {len(scan.ledger_torn)} 件ありました。行は変えず、"
                        "読み飛ばす部分として台帳に記録しました（完全だった行の末尾が失われた場合とは、区別できません）")
                    scan = primary.scan_origin(self.events_dir, origin_id)
            ledger_broken = any(p["kind"] == "ledger" for p in [*scan.problems, *self.event_problems])
            changed = False
            for session_id in scan.unclosed:
                read = scan.sessions.get(session_id)
                row = {"event": "recovered", "session_id": session_id, "count": 0, "last_sha256": None, "at": primary.now_iso()}
                if ledger_broken:
                    continue  # 台帳に不整合がある間は、セッションを閉じない（台帳へも書かない）
                if read is None:
                    # 台帳に開始を書いた後、最初のイベントを書く前に止まった（ファイルが失われた場合と区別できない。
                    # 従来のファイルがそのセッションのイベントを指していれば、下の照合で見つかる）
                    if self.read_only:
                        pending["sessions"] = pending.get("sessions", 0) + 1
                        continue
                    primary.append_ledger(self.events_dir, origin_id, row)
                    changed = True
                    continue
                if read.problems or any(p.get("session_id") == session_id for p in scan.problems):
                    # 不整合のあるセッション（台帳では終了しているのに、ファイルに終了の記録が無い＝末尾の切り詰めなど）は、
                    # 自動では閉じない（閉じると、切り詰めが見えなくなる）
                    continue
                if self.read_only:
                    pending["sessions"] = pending.get("sessions", 0) + 1
                    continue
                if not read.closed_by:
                    tails = len(read.tails)
                    primary.recover_session(self.events_dir, origin_id, session_id, read, recovered_by=self.session_id)
                    read = primary.read_session(primary.session_path(self.events_dir, origin_id, session_id))
                    self.startup_messages.append(
                        f"セッション {session_id} は終了の記録が無いまま終わっていました。記録は変えず、終了の印を追記しました"
                        + (f"（書き込み途中の断片 {tails} 件は残したまま、読み飛ばす部分として記録しました。"
                           "完全だった行の末尾が失われた場合とは、区別できません）" if tails else "")
                    )
                closing = "end" if read.closed_by == primary.KIND_SESSION_END else "recovered"
                primary.append_ledger(self.events_dir, origin_id, {**row, "event": closing, "count": read.last_seq,
                                                                   "last_sha256": read.last_sha256})
                changed = True
            if changed:
                scan = primary.scan_origin(self.events_dir, origin_id)
            self.event_problems += scan.problems
            self.event_notices += scan.notices
            # セッションの順は、台帳に開始を書いた順（追記だけなので、起動の順）。台帳に無いものは後ろに、開始の時刻の順
            for session_id in primary.session_order(scan.ledger, scan.sessions):
                read = scan.sessions.get(session_id)
                writer = primary.session_writer(session_id, read, scan.ledger.get(session_id))
                if writer is not None:
                    self._writers.append(writer)
                if read is not None:
                    (ordered if read.ok else damaged).extend(read.full_events())
        if self.event_problems:
            sessions = sorted({str(p.get("session_id") or p.get("origin_id")) for p in self.event_problems})
            known = sum(1 for p in self.event_problems if p.get("acknowledged"))
            reason = (
                f"一次記憶のイベントに不整合が {len(self.event_problems)} 件あります（セッション: {', '.join(sessions[:5])}"
                f"{' ほか' if len(sessions) > 5 else ''}。acm-events verify で確認してください"
                + (f"。うち {known} 件は承知の記録がありますが、直ってはいません" if known else "") + "）"
            )
            self._block_state_writes(reason)
        self._ordered_events = ordered
        self._check_layers(ordered, states)
        self._reconcile_mirrors(ordered, damaged, rows, states)
        self.open_repairs = primary.open_repairs(ordered)
        if self.open_repairs:
            self.startup_messages.append(
                f"[警告] 写しの修復の開始の記録に、結果の記録が無いものが {len(self.open_repairs)} 件あります"
                "（修復の途中で止まった可能性。repair-mirrors で、結果を確かめて記録します）")
        if self.unrecorded:
            detail = "・".join(f"{MIRROR_LABELS[name]} {count} 行" for name, count in self.unrecorded.items())
            self.startup_messages.append(
                f"一次記憶のイベントに記録の無い行があります（{detail}）。イベントを使わない版のコード（MVP21 以前）か、"
                "イベントの保存先なしで書かれた期間の記録です。その行自体が原始記録で、イベントは作りません（推測で補いません）"
            )
        self._update_withheld(announce=True)
        self.unprocessed = primary.unprocessed(ordered)
        if self.unprocessed:
            self.startup_messages.append(
                f"抽出の完了の記録が無い発言が {len(self.unprocessed)} 件あります（記録は残っています。再処理は行いません。"
                "完了の記録だけが失われた、反映済みの発言を含むことがあります。acm-events status で確認できます）"
            )
        if self.read_only:
            return
        self.event_log = primary.SessionLog(
            self.events_dir, store, self.session_id, member_id=self.member_id, project=self.project,
            stages=self._enabled_stages(),
            start_body={"mirrors": self._mirror_fingerprints()[0], "layers": self._layer_snapshot(),
                        "layer_notes": self.layer_notes},
        )

    def _layer_snapshot(self):
        """各記憶層の、いまの状態・大きさ・ハッシュ。問題のある層には held を付ける（次の起動の基準にしない）。"""
        snapshot = primary.layer_snapshot(self._layer_paths())
        for name in self.layer_problems:
            if name in snapshot:
                snapshot[name] = {**snapshot[name], "held": True, "problem": self.layer_problems[name]["status"]}
        return snapshot

    def _update_withheld(self, announce=False):
        """完全性を確かめられない層を、AI への入力に使わない層（withheld）として決める。ファイルは変えない。

        対象：完全性の基準と照らして問題のあった層（layer_problems：読めない・欠落・書き換え・正常な終了の後の変更）、
        一次記憶のイベントにある記録が無く補えなかった写し、保存先との対応を確かめられない写し。
        会話原文の行の欠落・対応だけの問題（基準の時点の内容は先頭に残っている）は、警告だけで、対象にしない。
        これらの層は、回答 AI・検索計画・抽出へ渡さず、「記録が無い」こととは区別して、層と状態を回答 AI へ伝える。
        """
        withheld = {}
        for name, check in self.layer_problems.items():
            withheld[primary.layer_kind(name)] = WITHHELD_STATES.get(check["status"], check["status"])
        for name in self.mirror_incomplete:
            if name != "conversation":
                withheld.setdefault(name, WITHHELD_INCOMPLETE)
        for name in self.unbound_mirrors:
            if name != "conversation":
                withheld.setdefault(name, WITHHELD_UNBOUND)
        changed = ("conversation" in withheld) != ("conversation" in self.withheld)
        self.withheld = {kind: withheld[kind] for kind in WITHHELD_ORDER if kind in withheld}
        if changed and self.memory_path:
            # 会話原文を確かめられないときは、発言 ID だけの記憶の所属も確かめられない（読み直して、範囲を決め直す）
            self.memory_source_problem = None
            try:
                self._load_memories(self.memory_path, self.history_path)
            except MemoryStoreError:
                pass
        if announce and self.withheld:
            names = "・".join(f"{primary.LAYER_LABELS.get(kind, kind)}（{state}）" for kind, state in self.withheld.items())
            self.startup_messages.append(
                f"[記憶の除外] 次の記憶層は、完全性を確かめられないため、回答 AI・検索・抽出への入力に使いません: {names}"
                "。記録が無いこととは区別して、回答 AI へ伝えます。ファイルは変えません。ほかの記憶層は、これまでどおり使います")

    def withheld_report(self):
        """回答 AI へ伝える、入力に使わなかった層と状態（[{"layer", "state"}]。値・パス・例外のメッセージは含めない）。"""
        return [{"layer": kind, "state": state} for kind, state in self.withheld.items()]

    def usable_working_memory(self):
        """AI へ渡す作業記憶。完全性を確かめられないときは、空（渡さない。ファイルと self.working_memory は変えない）。"""
        return empty_working_memory() if "working_memory" in self.withheld else self.working_memory

    def _usable_state(self):
        return [] if "memory_state" in self.withheld else self.memory_state

    def _usable_pending(self):
        return [] if "pending" in self.withheld else self.visible_pending()

    def _block_state_writes(self, reason, layers=("state", "decisions")):
        """食い違いを直せないとき、その層の確定（長期状態・保留・確認・取り消し／判断）を止める。

        layers が空（確定に関わらない層の食い違い）のときは、表示だけ。
        """
        if not layers:
            self.startup_messages.append(f"[食い違い] {reason}")
            return
        message = f"{reason}。記録を確かめるまで、このセッションでは確定しません"
        if "state" in layers and not self.write_blocked:
            self.write_blocked = message
        if "decisions" in layers and not self.decision_write_blocked:
            self.decision_write_blocked = message
        if "memories" in layers and not self.memory_write_blocked:
            self.memory_write_blocked = message
        if "working_memory" in layers and not self.working_memory_write_blocked:
            self.working_memory_write_blocked = message
        self.startup_messages.append(f"[食い違い] {message}")

    def _check_layers(self, ordered, states):
        """各記憶層のファイルを、一次記憶に記録した完全性の基準（events.check_layer）と照らす。何も書かない。

        欠落・書き換え・読み取りの失敗・読めない行・重複は、その層に関わる確定を止める（layer_problems）。
        正常な終了の後の、イベントに記録の無い追記・変更（旧版のコードの使用か、外部からの変更。区別できない）は、
        確定は止めず、表示して、このセッションの開始の記録に残す（layer_notes）。
        """
        self._anchors = primary.layer_anchors(ordered)
        self.layer_problems = {}
        self.layer_notes = {}
        self.layer_checks = {}
        unverified, baseline, tails = [], [], []
        for name, path in self._layer_paths().items():
            if not path:
                continue
            check = primary.check_layer(name, self._anchors.get(name), path, writers=self._writers)
            kind = primary.layer_kind(name)
            mirror = states.get(kind) if kind in states else None
            check = self._with_mirror_problems(check, mirror)
            self.layer_checks[name] = check
            status = check["status"]
            if status in primary.CHECK_PROBLEMS:
                self.layer_problems[name] = check
                if status == primary.CHECK_UNRECORDED:
                    # 旧版のコードの使用か、外部からの変更（区別できない）。安全側に倒す：検証済みの記憶として扱わず、
                    # この層と、この層に依存する確定を止める。この状態を、次の起動の基準にしない
                    self.layer_notes[name] = {"status": status, "detail": check["detail"], "extra_lines": check["extra_lines"]}
                    self._block_state_writes(
                        f"{primary.layer_label(name)}は、検証済みの記憶として扱えません: {check['detail']}"
                        "（イベントを使わない版のコード（MVP21 以前）の使用か、外部からの変更です。区別できません。"
                        "内容が正しいかは確かめられません。承知の記録（ack）や起動のし直しでは、解除されません。"
                        "正常に終了した時点のバックアップから戻してください）",
                        LAYER_BLOCKS.get(kind, ()))
                else:
                    self._block_state_writes(
                        f"{primary.layer_label(name)}の完全性を確かめられません: {check['detail']}"
                        "（バックアップから戻してください。一次記憶のイベントにある記録の欠落だけなら、repair-mirrors で修復できます）",
                        LAYER_BLOCKS.get(kind, ()))
            elif status == primary.CHECK_UNVERIFIED:
                unverified.append(name)
                self.layer_notes[name] = {"status": status}
            elif status == primary.CHECK_NO_ANCHOR and check["state"] == primary.STATE_PRESENT:
                baseline.append(name)
                self.layer_notes[name] = {"status": status}
            elif status == primary.CHECK_OK and check["extra_lines"] and kind in primary.LAYER_LOGS and kind not in MIRROR_LABELS:
                # 追記だけの層で、行にイベントの ID を持たないもの（従来の記憶・作業記憶の変更履歴・長期状態の変更履歴）：
                # 異常終了したセッションの後は、基準より後ろの行を、そのセッションが書いた行か、外部からの追記か、区別できない
                tails.append((name, check["extra_lines"]))
                self.layer_notes[name] = {"status": primary.CHECK_UNVERIFIED, "extra_lines": check["extra_lines"]}
        if unverified or tails:
            # 照合する基準が無い状態（異常終了の後）の扱い：確定は止めない・AI への入力に使う・この起動の開始の記録に、
            # 基準が無かったこと（layer_notes）とあわせて、いまの内容を記録し、以後の基準にする（docs/mvp-22.md の 5.8）
            names = [primary.layer_label(n) for n in unverified]
            names += [f"{primary.layer_label(n)}（基準より後ろの {count} 行）" for n, count in tails]
            self.startup_messages.append(
                "[警告] 終了を確かめられないセッション（異常終了か、一次記憶のイベントに不整合のあるセッション）の後のため、"
                "次の層は、内容を照合する基準がありません（存在と読み取りだけを確かめました）: "
                + "・".join(names)
                + "。そのセッション自身の書き込みか、外部からの変更かを、区別できません。確定は止めず、回答にも使います。"
                "いまの内容を、基準が無かったこととあわせて、このセッションの開始の記録（最初の記録を書くときに作ります）に残し、"
                "以後は、この内容を基準にします")
        if baseline:
            self.startup_messages.append(
                "記録の完全性の基準を、これから記録します（これより前の欠落は、確かめられません）: "
                + "・".join(primary.layer_label(n) for n in baseline))

    def _mirror_aliases(self, ordered):
        """利用者が bind-mirrors で対応付けた、以前の置き場所の指紋（写しの種類 → 指紋の集合。"" は、指紋の無いセッション）。"""
        relative, _ = self._mirror_fingerprints()
        aliases = {name: set() for name in MIRROR_LABELS}
        for event in ordered:
            if event["kind"] == primary.KIND_MIRROR_BIND and isinstance(event["body"], dict):
                body = event["body"]
                name = body.get("mirror")
                if name in aliases and body.get("to") == relative.get(name):
                    aliases[name] |= {f for f in body.get("from") or [] if isinstance(f, str)}
        return aliases

    def _reconcile_mirrors(self, ordered, damaged, rows, states):
        """一次記憶のイベント（正本）と、従来のファイルの写しを照らす。

        - イベントにあって写しに無い記録（イベントを書いた後、写しを書く前に止まった）：それが写しの末尾に続く記録なら、
          写しへ追記して補う（追記だけ）。途中が欠けているなど、末尾に続かないときは補わず、その層の書き込みを止める
          （正本は正常なので、利用者が repair-mirrors で確かめて修復できる。self.mirror_gaps に残す）
        - 写しにあってイベントに無い記録（イベントのファイルが失われた・切り詰められた）：補えない。その層の書き込みを止める
          （会話原文だけの食い違いは、現在値に関わらないので、警告だけ）
        - 写しを読めない・読めない行がある・基準の時点より短い（_check_layers の問題）：**補わない**（読めなかった行を、
          無い行として扱って書き足さない）。欠けている記録は mirror_gaps に残す
        - 写し先との対応を確かめられないセッション（保存先の構成を変えた後）：補わず、確定に関わる層は書き込みを止める。
          利用者が bind-mirrors で明示して対応付ける
        利用者の承知の記録（ack）があっても、照合の対象から外さない。
        """
        # 写しの種類に合うイベントかも確かめる（復旧の終了の印が、失われたイベントと同じ ID だった時期の記録のため）
        index = {name: {e["event_id"] for e in [*ordered, *damaged] if _mirror_name(e) == name} for name in MIRROR_LABELS}
        starts = {e["session_id"]: e["body"] for e in ordered if e["kind"] == primary.KIND_SESSION_START}
        relative, absolute = self._mirror_fingerprints()
        aliases = self._mirror_aliases(ordered)
        targets = self._mirror_targets()
        layers = {"conversation": (), "decisions": ("decisions",)}
        blocked = set()
        self.mirror_incomplete = set()
        self.mirror_gaps = {}
        self.unbound_mirror_events = {}
        self.unbound_mirrors = {}
        for name, entries in rows.items():
            missing = [(event_id, session) for event_id, session in entries if event_id not in index[name]]
            if not missing:
                continue
            blocked.add(name)
            sessions = sorted({s for _, s in missing if s})
            reason = (
                f"{MIRROR_LABELS[name]}に、一次記憶のイベントが見つからない記録が {len(missing)} 件あります"
                f"（イベントのファイルの欠落・切り詰めの可能性{'。セッション: ' + ', '.join(sessions[:5]) if sessions else ''}）"
            )
            if name == "conversation":
                self.startup_messages.append(f"[警告] {reason}")
            else:
                self._block_state_writes(reason, layers.get(name, ("state",)))
        for name in MIRROR_LABELS:
            if not targets.get(name) or (name == "decisions" and self.decision_problem):
                continue  # 読めない判断のログへは補わない（判断の記録は、読めるようになるまで止まっている）
            have = {event_id for event_id, _ in rows[name]}
            candidates = [e for e in ordered if _mirror_name(e) == name]

            def fingerprint(event):
                return (starts.get(event["session_id"], {}).get("mirrors") or {}).get(name) or ""

            accepted = {relative.get(name), absolute.get(name), *aliases[name]} - {None}
            mine = [e for e in candidates if fingerprint(e) in accepted]
            others = [e for e in candidates if fingerprint(e) not in accepted]
            if others:
                # 置き場所の対応を確かめられない（保存先の構成を変えた後など）。別のファイルへ写していた記録かもしれないので補わない。
                # 確かめられないことを、正常として扱わない：確定に関わる層は、利用者が対応付けるまで書き込みを止める
                self.unbound_mirror_events[name] = len(others)
                self.unbound_mirrors[name] = {
                    "from": sorted({fingerprint(e) for e in others}), "to": relative.get(name),
                    "sessions": len({e["session_id"] for e in others}), "events": len(others),
                    "present": sum(1 for e in others if e["event_id"] in have)}
                reason = (
                    f"{MIRROR_LABELS[name]}へ写したかを確かめられない一次記憶のイベントが {len(others)} 件あります"
                    "（イベントを書いたときと、保存先の構成が違います。このファイルとは照合していません。"
                    "同じ記録の続きなら、対話の CLI の bind-mirrors で、内容を確かめて対応付けてください）")
                if name == "conversation":
                    self.startup_messages.append(f"[警告] {reason}")
                else:
                    self._block_state_writes(reason, layers.get(name, ("state",)))
            missing = [e for e in mine if e["event_id"] not in have]
            if not missing:
                continue
            present = [i for i, e in enumerate(mine) if e["event_id"] in have]
            state = states[name]
            check = self.layer_checks.get(name, {})
            reason = None
            if name in blocked:
                reason = f"{MIRROR_LABELS[name]}に、一次記憶のイベントにある記録が {len(missing)} 件ありません（イベントの欠落もあるため、補いません）"
            elif name in self.layer_problems:
                # 読めない・欠けている・書き換わっている写しへは、追記しない（_check_layers が、確定を止めて表示している）
                self.mirror_gaps[name] = {"mine": mine, "missing": missing}
                self.startup_messages.append(
                    f"[警告] {MIRROR_LABELS[name]}に、一次記憶のイベントにある記録が {len(missing)} 件ありません"
                    "（このファイルの完全性を確かめられないため、自動では補いません。repair-mirrors で、修復できるかを確かめられます）")
                continue
            elif (present and mine.index(missing[0]) < present[-1]) or (
                    check.get("status") == primary.CHECK_NO_ANCHOR
                    and state["state"] in (primary.STATE_ABSENT, primary.STATE_EMPTY)
                    and len({e["session_id"] for e in missing}) > 1):
                # 途中の欠落。または、完全性の基準が無いのに、複数のセッションの記録がファイルごと無い
                # （書いた後に止まった1つのセッションの記録ではない。ファイルが失われた可能性）
                sessions = sorted({e["session_id"] for e in missing})
                self.mirror_gaps[name] = {"mine": mine, "missing": missing}
                reason = (
                    f"{MIRROR_LABELS[name]}に、一次記憶のイベントにある記録が {len(missing)} 件ありません"
                    f"（末尾に続く記録ではないため、自動では補いません。セッション: {', '.join(sessions[:5])}"
                    f"{' ほか' if len(sessions) > 5 else ''}。一次記憶は正常なので、対話の CLI の repair-mirrors で内容を確かめて修復できます）"
                )
            elif self._tail_position_unknown(name, mine, present, missing, state, starts):
                # 末尾に続く記録に見えるが、その位置を確かめられない（イベントに記録の無い行が、後ろにある）。推測で追記しない
                self.mirror_gaps[name] = {"mine": mine, "missing": missing}
                reason = (
                    f"{MIRROR_LABELS[name]}に、一次記憶のイベントにある記録が {len(missing)} 件ありません"
                    "（このファイルには、その後ろに、一次記憶のイベントに記録の無い行があり、元の位置を確かめられないため、"
                    "自動では補いません。対話の CLI の repair-mirrors で、修復できるかを確かめられます）")
            elif self.read_only:
                self.pending_recovery.setdefault("roll_forward", {})[name] = len(missing)
                continue
            else:
                try:
                    for event in missing:
                        self._roll_forward(name, event)
                except (HistoryError, StructuredMemoryError, DecisionError) as e:
                    reason = f"{MIRROR_LABELS[name]}へ、一次記憶のイベントにある記録を補えませんでした（{e}）"
                else:
                    self.startup_messages.append(
                        f"前回、一次記憶に記録した後に止まった記録 {len(missing)} 件を、{MIRROR_LABELS[name]}へ補いました"
                    )
            if reason:
                self.mirror_incomplete.add(name)
                if name == "conversation":
                    self.startup_messages.append(f"[警告] {reason}")
                else:
                    self._block_state_writes(reason, layers.get(name, ("state",)))

    def _tail_position_unknown(self, name, mine, present, missing, state, starts):
        """末尾に続く欠落（イベントを書いた後、写しを書く前に止まった記録）を、ファイルの末尾へ追記してよいかを確かめる。

        追記してよいのは、欠けている記録の元の位置が、いまのファイルの末尾だと確かめられるときだけ：
        - 写しにある直前のイベントの行の後ろに、イベントに記録の無い行が無い
        - 直前のイベントの行が写しに無いときは、いまのファイルが、欠けている記録のセッションの開始の時点の内容と同じ
          （開始の時点の基準が無ければ、従来どおり追記する：イベントを使い始める前の行の後ろに続く）
        確かめられないとき True（推測で追記しない。順序が変わりうる）。保留の却下は、行の順を持たないので対象外。
        """
        if name == "pending":
            return False
        entries = state["entries"]
        if present:
            last = mine[present[-1]]["event_id"]
            at = max(i for i, (event_id, _) in enumerate(entries) if event_id == last)
            return any(not event_id for event_id, _ in entries[at + 1:])
        anchor = ((starts.get(missing[0]["session_id"]) or {}).get("layers") or {}).get(name)
        if not isinstance(anchor, dict) or anchor.get("held") or anchor.get("sha256") is None:
            return False
        now = primary.layer_snapshot({name: self._mirror_targets()[name]}).get(name) or {}
        return (now.get("size"), now.get("sha256")) != (anchor.get("size"), anchor.get("sha256"))

    # --- 写し先の対応付け（利用者が明示して行う。bind-mirrors） ---

    def mirror_bind_plan(self):
        """保存先の構成を変えた後の、写し先の対応付けの計画を返す（何も書かない）。対応付けるものが無ければ空のリスト。

        計画は、写しの種類ごとの {"name", "label", "path", "from", "to", "sessions", "events", "present", "check"}。
        present は、対応を確かめられないセッションのイベントのうち、いまのファイルにある件数。check は、いまのファイルを
        完全性の基準と照らした結果（events.CHECK_*）。
        """
        if self.event_store is None:
            raise primary.EventError("一次記憶のイベントの保存先がありません")
        if self.event_problems:
            raise primary.EventError("一次記憶のイベントに不整合があるため、対応付けません（acm-events verify で確認してください）")
        targets = self._mirror_targets()
        return [{"name": name, "label": MIRROR_LABELS[name], "path": Path(targets[name]), **info,
                 "check": self.layer_checks.get(name, {}).get("status")}
                for name, info in self.unbound_mirrors.items()]

    def bind_mirrors(self, plans):
        """mirror_bind_plan の計画を実行する：以前の置き場所の指紋を、いまの置き場所の続きとして扱うことを、一次記憶に記録する。

        ファイルは変えない。記録するのは対応だけで、内容が正しいことの承認ではない（次の起動時に、対応付けたセッションの
        イベントも、いまのファイルと照らす。欠けていれば、確定は止まったままになる）。
        """
        if self.event_log is None:
            raise primary.EventError("一次記憶のイベントの保存先がありません（読み取り専用では対応付けません）")
        done = []
        for plan in plans:
            self.event_log.append(
                primary.KIND_MIRROR_BIND, primary.CLASS_ACT,
                {"mirror": plan["name"], "from": plan["from"], "to": plan["to"], "sessions": plan["sessions"],
                 "events": plan["events"], "present": plan["present"], "check": plan["check"]},
                actor={"role": "user", "id": self.member_id}, ext={"basis": primary.BASIS_HUMAN_APPROVED},
            )
            done.append(f"{plan['label']}: {plan['sessions']} セッション・{plan['events']} 件のイベントを、いまのファイルと対応付けました")
        return done

    # --- 写しの修復（利用者が明示して行う。repair-mirrors） ---

    def _mirror_line(self, name, event):
        """一次記憶のイベント1件を、従来のファイルの1行（改行つきの文字列）にする。_roll_forward が追記する行と同じ内容。"""
        mirror = {"event_id": event["event_id"], "event_session": event["session_id"]}
        body = event["body"]
        if name == "conversation":
            row = {**body["line"], "event_id": event["event_id"]}
        elif name == "decisions":
            return decision_memory.log_line(body["events"], mirror)
        else:
            row = {**body, **mirror}
        return json.dumps(row, ensure_ascii=False) + "\n"

    def mirror_repair_plan(self):
        """写しの欠落を、一次記憶のイベントから修復する計画を返す（何も書かない）。修復できなければ EventError。

        対象は、一次記憶が正常で（鎖・台帳の不整合が無く、写しが指すイベントがすべてあり）、一次記憶にある記録だけが欠けている
        ファイル。計画は、ファイルごとの {"name", "label", "path", "inserts": [{"line", "event"}], "before_state",
        "before_sha256", "after_sha256", "after_size", "content", "verified"}。既存の行は1バイトも変えず、順も変えず、
        欠けている行を、元の位置へ入れる。**元の位置を確かめられないときは、推測で入れない**（EventError）：
        - 入れる位置は、同じファイルにある、直前・直後のイベントの行の間。その間に別の行（一次記憶に記録の無い行など）が無ければ、
          位置は1つに決まる
        - 間に別の行があるときは、完全性の基準（修復後の内容が、基準の時点の内容と一致する位置）で確かめられる場合だけ、決まる
        - 完全性の基準がある範囲では、修復後の内容が基準と一致しなければ、修復しない（一次記憶に記録の無い行も失われている）
        verified は、修復後の内容を基準と照らせたか（基準より後ろの欠落だけなら False。位置が1つに決まる場合だけ修復する）。
        """
        if self.event_store is None:
            raise primary.EventError("一次記憶のイベントの保存先がありません")
        if self.event_problems:
            raise primary.EventError("一次記憶のイベントに不整合があるため、写しを修復できません（修復の元にする正本が正常ではありません。"
                                     "acm-events verify で確認し、イベントのディレクトリをバックアップから戻してください）")
        plans = []
        targets = self._mirror_targets()
        for name, gap in self.mirror_gaps.items():
            path = Path(targets[name])
            position = {e["event_id"]: i for i, e in enumerate(gap["mine"])}
            state, raw, error = primary.read_raw(path)
            if state == primary.STATE_UNREADABLE:
                raise primary.EventError(f"{MIRROR_LABELS[name]}を読み込めないため、修復しません（{path}: {error}）")
            if self.read_only and name == "decisions" and raw and not raw.endswith(b"\n"):
                # 判断のログの、書き込みが完了していない末尾は、書き込める起動（--apply）が、先に退避して取り除く。
                # 計画は、取り除いた後の内容で作る（計画の表示では、取り除かない）
                raw = raw[:raw.rfind(b"\n") + 1]
                self.pending_recovery["decision_tail"] = 1
            before = {"before_state": state, "before_sha256": hashlib.sha256(raw).hexdigest(), "before_size": len(raw)}
            if name == "pending":
                plans.append({"name": name, "label": MIRROR_LABELS[name], "path": path, **before,
                              "inserts": [{"line": None, "event": e} for e in gap["missing"]], "verified": False})
                continue
            merged = []  # (イベントの順の位置 か None, 行のバイト列)
            for number, chunk in enumerate(raw.splitlines(keepends=True), start=1):
                if not chunk.strip():
                    merged.append((None, chunk))
                    continue
                try:
                    row = json.loads(chunk.decode("utf-8-sig" if number == 1 else "utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as e:
                    if primary.json_prefix(chunk.rstrip(b"\r\n")):
                        merged.append((None, chunk))  # 追記の途中で止まった行（書きかけ）。そのまま残す
                        continue
                    raise primary.EventError(f"{MIRROR_LABELS[name]}の {number} 行目が読めないため、修復しません（{path}: {e}）") from e
                merged.append((position.get(row.get("event_id")) if isinstance(row, dict) else None, chunk))
            if merged and not merged[-1][1].endswith(b"\n"):
                merged[-1] = (merged[-1][0], merged[-1][1] + b"\n")
            # 欠けている記録を、直前・直後のイベントの行が同じもの同士のまとまりにする（まとまりの中の順は、イベントの順）
            ranks = sorted(rank for rank, _ in merged if rank is not None)
            blocks = {}
            for event in gap["missing"]:
                rank = position[event["event_id"]]
                before_rank = max((r for r in ranks if r < rank), default=None)
                after_rank = min((r for r in ranks if r > rank), default=None)
                blocks.setdefault((before_rank, after_rank), []).append(event)
            where = {rank: i for i, (rank, _) in enumerate(merged) if rank is not None}
            choices = []  # まとまりごとの、入れられる位置（merged の添字。その前に入れる）
            for (before_rank, after_rank), events in blocks.items():
                low = where[before_rank] + 1 if before_rank is not None else 0
                high = where[after_rank] if after_rank is not None else len(merged)
                # 空行は、位置の候補を増やさない
                slots = [low] + [i + 1 for i in range(low, high) if merged[i][1].strip()]
                choices.append((events, slots))
            anchors = self._anchors.get(name)
            inserted = {position[e["event_id"]] for e in gap["missing"]}

            def build(picks):
                out = list(merged)
                for (events, _), slot in sorted(zip(choices, picks), key=lambda item: -item[1]):
                    out[slot:slot] = [(position[e["event_id"]], self._mirror_line(name, e).encode("utf-8")) for e in events]
                return out

            combos = 1
            for _, slots in choices:
                combos *= len(slots)
            if combos > 4096:
                raise primary.EventError(f"{MIRROR_LABELS[name]}の欠けている記録の位置の候補が多すぎるため、修復しません（{path}）")
            found = []
            for picks in itertools.product(*(slots for _, slots in choices)):
                candidate = build(picks)
                content = b"".join(chunk for _, chunk in candidate)
                check = primary.check_layer(name, primary.good_anchors(anchors), content=content, quiet=False)
                covered = False
                if check["anchor"] is not None and check["status"] not in primary.CHECK_PROBLEMS:
                    # 基準が、入れた行のすべてを含む範囲まであるか（含まなければ、位置を基準で確かめたことにならない）
                    offset, last_inserted_end = 0, 0
                    for rank, chunk in candidate:
                        offset += len(primary.layer_bytes(chunk))
                        if rank in inserted:
                            last_inserted_end = offset
                    covered = check["anchor"]["size"] >= last_inserted_end
                found.append((candidate, content, check, covered))
            if combos > 1:
                matches = [f for f in found if f[3]]
                if len(matches) != 1:
                    raise primary.EventError(
                        f"{MIRROR_LABELS[name]}の欠けている記録の、元の位置を確かめられないため、修復しません"
                        "（直前・直後のイベントの行の間に、一次記憶に記録の無い行があります。推測では入れません。"
                        f"バックアップから戻してください。{path}）")
                candidate, content, check, covered = matches[0]
            else:
                candidate, content, check, covered = found[0]
                if check["status"] in primary.CHECK_PROBLEMS:
                    raise primary.EventError(
                        f"{MIRROR_LABELS[name]}は、一次記憶のイベントにある記録を補っても、記録した時点の内容に戻りません"
                        f"（{check['detail']}。一次記憶に記録の無い行も失われています。修復しません。"
                        f"バックアップから戻してください。{path}）")
            lines = {rank: i for i, (rank, _) in enumerate(candidate, start=1) if rank is not None}
            inserts = [{"event": e, "line": lines[position[e["event_id"]]]} for e in gap["missing"]]
            # 修復後のファイル全体を、起動時と同じ通常の照合にかける（欠落を補っても、記録の無い追記などが残るなら、
            # 修復後も、この層の停止と、AI への入力からの除外は続く。修復後の内容は、正常の基準にしない）
            after = self._judge_layer(name, content)
            remaining = after["status"] if after["status"] in primary.CHECK_PROBLEMS else None
            plans.append({"name": name, "label": MIRROR_LABELS[name], "path": path, "inserts": inserts, "content": content,
                          **before, "after_sha256": hashlib.sha256(content).hexdigest(), "after_size": len(content),
                          "verified": covered and remaining is None, "after_problem": remaining,
                          "after_check": after if remaining else None})
        return plans

    @staticmethod
    def plan_id(plans):
        """計画の指紋（対象のファイルの修復前の内容・入れる記録・修復後の内容から決まる）。計画を確かめてから実行するために使う。"""
        return primary.sha256_text(primary.canonical([
            [p["name"], p.get("before_state"), p.get("before_sha256"), p.get("after_sha256"),
             p.get("from"), p.get("to"), [i["event"]["event_id"] for i in p.get("inserts", [])]]
            + ([p["after_problem"]] if p.get("after_problem") else [])  # 修復後に残る問題も、計画の内容に含める
            for p in plans]))[:12]

    def resolve_open_repairs(self):
        """開始の記録だけがある写しの修復（途中で止まった修復）の結果を、いまのファイルから確かめて記録する。説明を返す。"""
        if self.event_log is None:
            raise primary.EventError("一次記憶のイベントの保存先がありません（読み取り専用では記録しません）")
        notes = []
        targets = self._mirror_targets()
        done = {e["body"].get("repair") for e in self._ordered_events if e["kind"] == primary.KIND_REPAIR_DONE}
        for event in self._ordered_events:
            body = event["body"]
            if event["kind"] != primary.KIND_REPAIR_MIRROR or body.get("version") != 2 or event["event_id"] in done:
                continue
            name = body.get("mirror")
            path = targets.get(name)
            outcome = "unknown"
            after = {}
            if path:
                state, raw, _ = primary.read_raw(path)
                if name == "pending":
                    applied = {p.get("dismissal_event_id") for p in self.memory_pending}
                    inserted = body.get("inserted") or []
                    outcome = ("applied" if all(i in applied for i in inserted)
                               else "not_applied" if not any(i in applied for i in inserted) else "unknown")
                elif state != primary.STATE_UNREADABLE and isinstance(body.get("after_size"), int):
                    target = [{"state": primary.STATE_PRESENT, "size": body["after_size"], "sha256": body.get("after_sha256"),
                               "at": "repair", "tentative": False}]
                    if primary.check_layer(name, target, content=raw, quiet=False)["status"] not in primary.CHECK_PROBLEMS:
                        outcome = "applied"  # 修復後の内容が、いまのファイルの先頭にそのまま残っている
                        after = {"after_sha256": body.get("after_sha256"), "after_size": body["after_size"]}
                        if body.get("after_problem") in primary.CHECK_PROBLEMS:
                            after["after_problem"] = body["after_problem"]  # 修復後の内容を、正常の基準にしない
                    elif hashlib.sha256(raw).hexdigest() == body.get("before_sha256"):
                        outcome = "not_applied"
                if name != "pending" and outcome != "applied":
                    try:  # 止まった修復が残した一時ファイル（元のファイルではない）
                        Path(path).with_name(f"{Path(path).name}.repair-tmp").unlink()
                    except OSError:
                        pass
            self.event_log.append(
                primary.KIND_REPAIR_DONE, primary.CLASS_PROCESS,
                {"repair": event["event_id"], "mirror": name, "outcome": outcome, "resumed": True, **after},
                actor={"role": "system"},
            )
            label = {"applied": "置き換えは済んでいました", "not_applied": "置き換えは行われていませんでした",
                     "unknown": "結果を確かめられません"}[outcome]
            notes.append(f"途中で止まっていた{MIRROR_LABELS.get(name, name)}の修復（セッション {event['session_id']}）: {label}")
        self.open_repairs = []
        return notes

    def repair_mirrors(self, plans):
        """mirror_repair_plan の計画を実行する。実行したことの説明（文字列のリスト）を返す。失敗は EventError。

        手順（ファイルごと）：(1) 対象のファイルが、計画を作ったときと同じ内容であることを確かめる（変わった・消えた・空になった
        ときは、その計画では修復しない） (2) 修復後の内容を一時ファイルへ書き、従来の読み込みで読めること（判断のログは、
        再構成できること）を確かめる (3) 修復の開始を、一次記憶のイベントに書く (4) 修復前のファイルを、別名
        （.before-repair.<内容のハッシュ>）で残す (5) 一時ファイルを、元の名前へ置き換える（1回の操作。途中の状態のファイルは
        見えない） (6) 修復の結果を、一次記憶のイベントに書く。長期保留（却下の反映）も、開始と結果を書く。
        どこで止まっても、元のファイルは修復前か修復後のどちらかで、再実行すると、止まった修復の結果を確かめて記録してから
        （resolve_open_repairs）、計画を作り直して続きを行う。実行した後は、このセッションを使い続けず、起動し直す。
        """
        if self.event_log is None:
            raise primary.EventError("一次記憶のイベントの保存先がありません（読み取り専用では修復しません）")
        done = []
        plan_id = self.plan_id(plans)
        for plan in plans:
            name, path = plan["name"], plan["path"]
            state, raw, error = primary.read_raw(path)
            if state != plan["before_state"] or hashlib.sha256(raw).hexdigest() != plan["before_sha256"]:
                raise primary.EventError(
                    f"{plan['label']}が、計画を作った後に変わっています（いまの状態: {primary.STATE_LABELS.get(state, state)}）。"
                    "この計画では修復しません。計画を作り直してください")
            begin = {"version": 2, "plan": plan_id, "mirror": name,
                     "inserted": [i["event"]["event_id"] for i in plan["inserts"]],
                     "lines": [i["line"] for i in plan["inserts"]],
                     "before_sha256": plan["before_sha256"], "before_size": plan["before_size"],
                     "after_sha256": plan.get("after_sha256"), "after_size": plan.get("after_size"),
                     "verified": plan.get("verified", False)}
            if plan.get("after_problem"):
                # 修復後も通常の照合で問題が残る：修復後の内容を、正常の基準にしない（events.layer_anchors が held として扱う）
                begin["after_problem"] = plan["after_problem"]
            if name == "pending":
                started = self._record_repair(begin)
                try:
                    for insert in plan["inserts"]:
                        body = insert["event"]["body"]
                        self._apply_dismissal(body["pending_id"], body["dismissed_at"], insert["event"])
                except StructuredMemoryError as e:
                    self._record_repair_done(started, name, "failed", reason=str(e))
                    raise primary.EventError(f"長期保留を修復できません: {e}") from e
                self._record_repair_done(started, name, "applied")
                done.append(f"{plan['label']}: 却下 {len(plan['inserts'])} 件を反映しました")
                continue
            temporary = path.with_name(f"{path.name}.repair-tmp")
            started = None
            try:
                with open(temporary, "wb") as f:
                    f.write(plan["content"])
                    f.flush()
                    os.fsync(f.fileno())
                if name == "decisions":
                    decision_memory.load_state(temporary)
                elif name == "conversation":
                    check = sources.read_conversation(temporary)
                    if not check.readable:
                        raise HistoryError(check.error or "読めません")
                elif name == "confirmations":
                    load_confirmations(temporary)
                else:
                    load_reverts(temporary)
                started = self._record_repair(begin)
                backup = path.with_name(f"{path.name}.before-repair.{plan['before_sha256'][:16]}")
                if not backup.exists():
                    staging = backup.with_name(backup.name + ".tmp")
                    with open(staging, "wb") as f:
                        f.write(raw)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(staging, backup)
                os.replace(temporary, path)
            except (OSError, DecisionError, HistoryError, ConfirmationError, RevertError, StructuredMemoryError,
                    primary.EventError) as e:
                try:
                    temporary.unlink()
                except OSError:
                    pass
                if started is not None:
                    try:
                        self._record_repair_done(started, name, "not_applied", reason=str(e))
                    except primary.EventError:
                        pass
                if isinstance(e, primary.EventError):
                    raise
                raise primary.EventError(f"{plan['label']}を修復できませんでした（元のファイルは変えていません）: {e}") from e
            remaining = {"after_problem": plan["after_problem"]} if plan.get("after_problem") else {}
            self._record_repair_done(started, name, "applied", after_check=plan.get("after_check"),
                                     after_sha256=plan["after_sha256"], after_size=plan["after_size"], **remaining)
            done.append(f"{plan['label']}: {len(plan['inserts'])} 行を補いました（修復前のファイル: {backup.name}）")
            if remaining:
                done.append(f"{plan['label']}: 修復後も、次の問題が残るため、この層の確定の停止と、AI への入力からの除外は続きます"
                            f"（修復後の内容は、正常の基準にしません）: {plan['after_check']['detail']}")
        self._conversation_cache = None
        return done

    def _record_repair(self, body):
        return self.event_log.append(
            primary.KIND_REPAIR_MIRROR, primary.CLASS_ACT, body,
            actor={"role": "user", "id": self.member_id}, ext={"basis": primary.BASIS_HUMAN_APPROVED})

    def _record_repair_done(self, started, name, outcome, after_check=None, **fields):
        self.event_log.append(
            primary.KIND_REPAIR_DONE, primary.CLASS_PROCESS,
            {"repair": started["event_id"], "mirror": name, "outcome": outcome, **fields}, actor={"role": "system"})
        if outcome == "applied":
            if after_check is not None:
                self._keep_repaired_problem(name, after_check)
            else:
                self._clear_repaired_layer(name)

    def _keep_repaired_problem(self, name, check):
        """修復後も、通常の照合で問題が残る層：問題を、修復後の内容での照合の結果にする（停止・除外を続け、終了の記録に、
        問題のある状態（held）として残す。修復計画で示したとおり）。"""
        self.layer_problems[name] = check
        self.mirror_incomplete.discard(name)
        self.layer_checks[name] = check
        self._block_state_writes(f"{primary.layer_label(name)}は、修復の後も、検証済みの記憶として扱えません: {check['detail']}",
                                 LAYER_BLOCKS.get(primary.layer_kind(name), ()))
        self._update_withheld()

    def _clear_repaired_layer(self, name):
        """修復で、記録した時点の内容に戻った層を、問題のある層から外す（終了の記録に、問題のある状態として残さない）。

        外すのは、修復後のファイル全体を、起動時と同じ通常の照合（_judge_layer）にかけて、問題が無いときだけ：追記だけの層は、
        基準の時点の内容が先頭に残り、基準より後ろに記録の無い追記が無く、読めない行・重複が無いこと。書き換える層（長期保留）は、
        基準と同じ内容であること。正常な終了の後の、記録の無い追記・変更は、修復では直らない（外さない）。
        """
        problem = self.layer_problems.get(name)
        path = self._layer_paths().get(name)
        if not problem or not path:
            return
        is_log = primary.layer_kind(name) in primary.LAYER_LOGS
        if is_log and problem["status"] not in (primary.CHECK_LOST, primary.CHECK_CHANGED):
            return
        good = primary.good_anchors(self._anchors.get(name))
        if not good:
            return
        if is_log:
            state, raw, _ = primary.read_raw(path)
            if state == primary.STATE_UNREADABLE:
                return
            check = self._judge_layer(name, raw)  # ファイル全体の通常の照合（基準より後ろの、記録の無い追記も見る）
        else:
            check = primary.check_layer(name, good, path, quiet=False)
        if check["status"] != primary.CHECK_OK:
            return
        del self.layer_problems[name]
        self.mirror_incomplete.discard(name)
        self._update_withheld()

    def _roll_forward(self, name, event):
        """一次記憶のイベント1件を、従来のファイルの写しへ追記する（イベントの内容のとおり。判断はしない）。"""
        mirror = {"event_id": event["event_id"], "event_session": event["session_id"]}
        body = event["body"]
        if name == "conversation":
            append_history(self.history_path, [{**body["line"], "event_id": event["event_id"]}])
            self._conversation_cache = None
        elif name == "confirmations":
            row = {**body, **mirror}
            append_confirmation(self.memory_confirmations_path, row)
            self.confirmations.append(row)
        elif name == "reverts":
            row = {**body, **mirror}
            append_revert(self.memory_reverts_path, row)
            self.reverts.append(row)
        elif name == "decisions":
            # 追記する前に、適用できることを確かめる
            decision_memory.replay([*decision_memory.load_events(self.decision_path), *body["events"]])
            decision_memory.append_events(self.decision_path, body["events"], extra=mirror)
        else:
            self._apply_dismissal(body["pending_id"], body["dismissed_at"], event)

    def _mirror(self, event):
        return {"event_id": event["event_id"], "event_session": event["session_id"]} if event else {}

    def _stage(self, stage, outcome, outputs=None):
        """抽出の段階の結果を、処理の記録として残す。書けなくても会話は止めない（次の発言の記録で失敗として現れる）。"""
        if self.event_log is None or not self.current_event_id or stage not in self.event_log.stages:
            return
        try:
            self.event_log.append(
                primary.KIND_STAGE, primary.CLASS_PROCESS,
                {"target": self.current_event_id, "utterance_id": self.current_utterance_id, "stage": stage,
                 "outcome": outcome, "outputs": outputs},
                actor={"role": "system"}, sync=False,
            )
        except primary.EventError:
            pass

    def record_command(self, user_text):
        """利用者のコマンド入力（/confirm p001 など）を、一次記憶に操作の記録として残す。警告メッセージを返す。"""
        if self.event_log is None:
            return []
        try:
            self.event_log.append(primary.KIND_COMMAND, primary.CLASS_ACT, {"text": user_text},
                                  actor={"role": "user", "id": self.member_id},
                                  uttered_at=self.input_received_at or sources.now_iso())
        except primary.EventError as e:
            return [f"コマンドの入力を一次記憶へ記録できませんでした: {e}"]
        return []

    def event_interruption_warnings(self):
        """イベントの追記の途中で中断され、以後のイベントを書かない状態になったこと、会話原文への写しを止めたことを、
        それぞれ1回だけ伝える（警告メッセージのリスト）。"""
        warnings = []
        if self.event_log is not None and self.event_log.interrupted and not self._interruption_announced:
            self._interruption_announced = True
            warnings.append(primary.INTERRUPTED + "。このセッションでは、発言の記録・回答・記憶の確定を行えません。終了して、起動し直してください")
        if self._conversation_mirror_stopped and not self._mirror_stop_announced:
            self._mirror_stop_announced = True
            warnings.append(self._conversation_mirror_stopped)
        return warnings

    def _event_seq(self):
        """一次記憶のイベントの、いまの通し番号（イベントを書いたかを、後で _event_written_since で確かめるため）。"""
        return self.event_log.seq if self.event_log is not None else 0

    def _event_written_since(self, seq):
        """通し番号 seq の後に、一次記憶へイベントを書いたか（書けたかどうかが分からない状態を含む）。

        イベントを書いた後、写しへ書き終える前に抜けたかの判定に使う。通し番号は、書けたと確かめた後に進む。進む前に中断されると、
        書き手は中断の状態（interrupted）になり、以後イベントを書かない（events.SessionLog）。
        """
        return self.event_log is not None and (self.event_log.seq > seq or self.event_log.interrupted)

    def _conversation_interrupted(self, phase, written, current):
        """_write_conversation が、一次記憶へイベントを書いた後、会話原文へ写し終える前に抜けたときの扱い。"""
        if phase == "events":
            lines = list(written)
            if current is not None and self.event_log.seq > current[1] and not self.event_log.interrupted:
                # 書いている行のイベントは書けた（通し番号が進み、中断の状態でもない）が、呼び出し側へ戻る前に抜けた
                line = current[0]
                lines.append({**line, "event_id": primary.event_id_for(
                    self.event_log.origin_id, self.event_log.session_id, self.event_log.seq)})
            # 写し残しにする（次に書くときに、先に写す。一次記憶を書けない状態なら、次の起動時に補う）
            self._conversation_backlog = [*self._conversation_backlog, *lines]
            for line in lines:
                self._own_utterances[line["id"]] = line["project"]
        elif phase == "mirror" and not self._conversation_mirror_stopped:
            self._conversation_mirror_stopped = (
                "会話原文へ写している途中で中断されたため、写しを書けたかどうかが分かりません。重ねて書かないよう、このセッションでは、"
                "会話原文へ写しません（発言は一次記憶に記録しています。次の起動時に、会話原文へ補います）")

    def close(self):
        """セッションを終える。一次記憶に終了の記録を書く（書かずに終わっても、次の起動で閉じる）。警告メッセージを返す。"""
        if self.event_log is None:
            return []
        if self.event_log.broken and (self.event_log.seq or self.event_log.interrupted):
            # 中断のときは、番号を進める前でも、開始の記録がファイルにあることがある
            reason = self.event_log.broken
            self.event_log.close()
            return [f"一次記憶のイベントの保存を止めているため、終了の記録を書きませんでした（{reason}）。"
                    "次の起動で、終了の記録が無いセッションとして閉じます"]
        try:
            self.event_log.close({"layers": self._layer_snapshot()} if self.event_log.seq else None)
        except primary.EventError as e:
            return [str(e)]
        return []

    def _write_conversation(self, lines, extract=False):
        """出典の項目を付けた発言の行を保存する。一次記憶のイベントを先に書き、会話原文へは写しとして書く。

        extract は、その利用者の発言が記憶の抽出の対象か（通常のターンの発言）。保存できなければ HistoryError。

        一次記憶のイベントを書いた後、会話原文へ写し終える前に抜けた（Ctrl+C の KeyboardInterrupt など、例外の種類を問わない）
        ときは、写しへの書き込みの失敗と同じに扱う：
        - イベントを書いている間に抜けた：書けたイベントの行を、写し残し（_conversation_backlog）にする。次に書くときに、先に
          （同じ順で）写す（会話原文の途中に欠けを作らない）
        - 会話原文へ書いている間に抜けた：書けたかどうかが分からない（重ねて書くと重複し、書かないと欠ける）ので、このセッションでは、
          会話原文へ写さない（_conversation_mirror_stopped）。一次記憶には記録するので、次の起動時に、末尾に続く記録として補う
        """
        written = []
        last_user = None
        current = None  # 一次記憶へ書いている行と、書く前の通し番号
        phase = "events"
        try:
            for line in lines:
                is_user = line["speaker"] == sources.SPEAKER_USER
                mirror = {}
                if self.event_log is not None:
                    current = (line, self.event_log.seq)
                    try:
                        event = self.event_log.append(
                            primary.KIND_UTTERANCE, primary.CLASS_SOURCE, {"line": line, "extract": bool(extract and is_user)},
                            actor={"role": line["speaker"], "id": self.member_id if is_user else None},
                            uttered_at=line["uttered_at"],
                        )
                    except primary.EventError as e:
                        raise HistoryError(f"発言を一次記憶へ保存できませんでした: {e}") from e
                    mirror = {"event_id": event["event_id"]}
                written.append({**line, **mirror})
                current = None
                if is_user:
                    last_user = written[-1]
            if self.history_path and self._conversation_mirror_stopped:
                # 写しを止めている：一次記憶には記録済み。次の起動時に補う
                phase = "done"
            elif self.history_path:
                # 前に写せなかった行があれば、先に（同じ順で）写す。会話原文の行の順を、一次記憶のイベントの順と同じに保つ
                waiting = [*self._conversation_backlog, *written]
                phase = "mirror"
                try:
                    append_history(self.history_path, waiting)
                except HistoryError:
                    phase = "done"
                    if self.event_log is not None:
                        self._conversation_backlog = waiting  # 一次記憶には記録済み。次に書くとき（か、次の起動時）に写す
                    raise
                phase = "done"
                self._conversation_backlog = []
                for line in waiting:
                    self._own_utterances[line["id"]] = line["project"]
        except BaseException:
            if self.event_log is not None and self.history_path:
                self._conversation_interrupted(phase, written, current)
            raise
        for line in written:
            self._own_utterances[line["id"]] = line["project"]
        if last_user:
            self.current_utterance_id = last_user["id"]
            self.current_event_id = last_user.get("event_id")

    def _load_memories(self, memory_path, history_path):
        """従来の記憶を読み込み、それぞれのプロジェクトの範囲を決める（MVP20）。

        project も scope も無く utterance_id だけがある記憶（MVP19 の記憶）は、会話原文のその発言のプロジェクトを使う。
        会話原文を読めなければ、その記憶の範囲は「出典を確かめられない」にし、検索の対象にしない
        （推測しない。確かめられない記憶を、全プロジェクト共通のように渡さない。件数は利用者と回答 AI へ示す）。
        """
        records = load_memories(memory_path, with_source=True)
        index = None
        if any("project" not in r and r.get("scope") is None and r.get("utterance_id") for r in records):
            if not history_path:
                self.memory_source_problem = "会話原文の保存先が設定されていません"
            elif "conversation" in self.withheld:
                # 完全性を確かめられない会話原文から、記憶の所属を決めない（その記憶は、検索の対象にしない）
                self.memory_source_problem = "会話原文の完全性を確かめられません"
            else:
                log = sources.read_conversation(history_path)
                if log.readable:
                    index = log.by_id()
                    # 読めない行があれば、その行の発言は確かめられない（読めた行だけを使い、読めない行があることを示す。
                    # 読めない行を、無い行として扱わない）
                    broken = [p for p in log.problems if p["kind"] in ("broken_utf8", "broken_json", "invalid_record")]
                    if broken:
                        self.memory_source_problem = (
                            f"会話原文に、読めない行が {len(broken)} 行あります（{broken[0]['line']} 行目など。"
                            "その行の発言は確かめられません）")
                else:
                    self.memory_source_problem = log.error or "会話原文のファイルがありません"
        self.memories = [{"text": r["text"], "origin": r["origin"], "evidence": r["evidence"]} for r in records]
        self.memory_scopes = [memory_scope(r, index) for r in records]

    def visible_memories(self):
        """検索の対象にする従来の記憶（このセッションのプロジェクト・全プロジェクト共通・不明）と、範囲の件数。

        自分のプロジェクト以外の記憶には、回答 AI へ示す範囲の印（scope）を付けた複製を返す（MVP20）。
        """
        visible = []
        counts = {"project": self.project, "searched": 0, "other_projects": 0, "unknown": 0, "shared": 0,
                  "excluded_unknown": 0, "unverified": 0, "invalid": 0}
        excluded = {SCOPE_UNKNOWN: "excluded_unknown", SCOPE_UNVERIFIED: "unverified", SCOPE_INVALID: "invalid"}
        for memory, scope in zip(self.memories, self.memory_scopes):
            if not scope_visible(scope, self.project, self.include_unknown_memories):
                counts[excluded.get(scope[0], "other_projects")] += 1
                continue
            label = scope_label(scope, self.project)
            if scope[0] == SCOPE_UNKNOWN:
                counts["unknown"] += 1
            elif scope[0] == SCOPE_GLOBAL:
                counts["shared"] += 1
            visible.append({**memory, "scope": label} if label else memory)
        counts["searched"] = len(visible)
        return visible, counts

    def begin_turn(self):
        """入力1つの処理を始める。ターンの番号を進め、AI呼び出しの記録に付けられるようにする。"""
        self.turn += 1
        # 判断の記憶を使うセッションだけ記録する（使わないセッションの時刻の取り方は変えない）
        self.turn_started_at = timestamp_now() if self.decision_path else None
        self.input_received_at = sources.now_iso()
        self.current_utterance_id = None
        self.current_event_id = None
        if hasattr(self.llm, "turn"):
            self.llm.turn = self.turn

    # --- 保留の確認 ---

    def unresolved_pending(self):
        return [p for p in self.memory_pending if p["status"] == PENDING_STATUS_UNRESOLVED]

    def pending_scope(self, pending):
        """保留を作った発言のプロジェクトの範囲（memory.own_scope の形）。MVP22。

        保留のファイルには所属の項目を足さず（旧版のコードが保存のときに落とすため）、保留の根拠の発言 ID から、
        会話原文のその発言に記録されたプロジェクトをたどる（推測ではない）。発言 ID の無い保留（MVP18 まで）は「不明」、
        たどれない保留は「出典を確かめられない」。
        """
        utterance_id = pending.get("utterance_id")
        if not utterance_id:
            return (SCOPE_UNKNOWN, None)
        if utterance_id in self._own_utterances:
            return own_scope(self._own_utterances[utterance_id])
        if "conversation" in self.withheld:
            return (SCOPE_UNVERIFIED, None)  # 完全性を確かめられない会話原文から、所属を決めない
        log = self._conversation_log()
        if log is None or not log.readable:
            return (SCOPE_UNVERIFIED, None)
        found = log.by_id().get(utterance_id) or []
        if len(found) != 1 or not found[0].project_known:
            return (SCOPE_UNVERIFIED, None)
        return own_scope(found[0].project)

    def pending_visible(self, pending):
        """このセッションで扱う保留か。規則は従来の記憶と同じ（memory.scope_visible）：自分のプロジェクトの保留だけ。
        不明の保留は、プロジェクト未指定のセッションでだけ扱う（プロジェクトを使わない既存の利用者の互換性）。"""
        return scope_visible(self.pending_scope(pending), self.project)

    def visible_pending(self):
        """このセッションのプロジェクトの、未解決の保留。別のプロジェクト・所属を確かめられない保留は含めない。"""
        return [p for p in self.unresolved_pending() if self.pending_visible(p)]

    def hidden_pending_count(self):
        """このセッションで扱わない未解決の保留の件数（無いことと混同させないために示す。判断 d005）。"""
        return len(self.unresolved_pending()) - len(self.visible_pending())

    def _pending(self, pending_id):
        return next((p for p in self.memory_pending if p["id"] == pending_id), None)

    def _own_pending(self, pending_id):
        """利用者が ID で指定した保留。このセッションのプロジェクトのものでなければ ConfirmationError。"""
        pending = self._pending(pending_id)
        if pending is None:
            raise ConfirmationError(f"保留 {pending_id} はありません")
        if not self.pending_visible(pending):
            raise ConfirmationError(
                f"保留 {pending_id} は、このセッションのプロジェクトの保留ではない（か、所属を確かめられない）ため、ここでは扱いません"
            )
        return pending

    def _history(self):
        """長期状態の変更履歴を読み込む。保存先が無ければ空。読めなければ StructuredMemoryError。"""
        return load_memory_history(self.memory_history_path) if self.memory_history_path else []

    def _log(self, name, confirmation_id, pending_id, **fields):
        """確認ログへイベントを追記し、追記できたものだけをメモリ上にも持つ。

        一次記憶のイベントを書いた後、確認ログへ写し終える前に抜けたときは、写しへの書き込みの失敗と同じに扱い、
        このセッションでは長期状態を書き換えない（_append_decisions と同じ）。
        """
        before = self._event_seq()
        try:
            return self._log_mirrored(name, confirmation_id, pending_id, **fields)
        except BaseException:
            if self._event_written_since(before) and not self.write_blocked:
                self.write_blocked = mirror_interrupted("確認ログ")
            raise

    def _log_mirrored(self, name, confirmation_id, pending_id, **fields):
        event = {
            "event": name,
            "confirmation_id": confirmation_id,
            "pending_id": pending_id,
            "timestamp": timestamp_now(),
            **fields,
        }
        recorded = None
        if self.event_log is not None:
            # MVP22: 一次記憶のイベントを先に書く（書けなければ、確認ログにも書かない）
            klass = primary.CLASS_ACT if name == EVENT_APPROVAL else (
                primary.CLASS_TRANSITION if name in (EVENT_COMMIT, EVENT_APPLIED, EVENT_FAILED) else primary.CLASS_SOURCE)
            ext = {}
            if name == EVENT_COMMIT:
                approved = any(e["event"] == EVENT_APPROVAL and e.get("approved")
                               for e in events_of(self.confirmations, confirmation_id))
                ext = {"basis": primary.BASIS_HUMAN_APPROVED if approved else primary.BASIS_AUTO_VALIDATED}
            try:
                recorded = self.event_log.append(f"{primary.KIND_CONFIRMATION}.{name}", klass, event,
                                                 actor={"role": "user" if name == EVENT_APPROVAL else "system"}, ext=ext)
            except primary.EventError as e:
                raise ConfirmationError(f"確認の記録を一次記憶へ保存できませんでした: {e}") from e
            event = {**event, **self._mirror(recorded)}
        try:
            append_confirmation(self.memory_confirmations_path, event)
        except PartialWriteError as e:
            # 確認ログの末尾が壊れている可能性があるので、以後は長期状態を書き換えない
            self.write_blocked = str(e)
            raise ConfirmationError(str(e)) from e
        except ConfirmationError as e:
            if recorded is not None:
                # 一次記憶には記録済み。確認ログに続きを書くと途中が欠けるので、このセッションでは書き換えない
                self.write_blocked = f"確認ログへ記録を写せませんでした（一次記憶には記録済みで、次の起動時に補います）: {e}"
            raise
        self.confirmations.append(event)
        return event

    def _save_conversation(self, role, content, confirmation_id, confirmation_event):
        """確認の質問・回答・承認を会話原文へ追記する。失敗したら HistoryError を、成功したら None を返す。

        呼び出し側は、保存できなかった発言を使って確認を進めない。
        途中まで書かれた行を取り除けなかったときは、以後は長期状態を書き換えない。
        """
        return self._append_conversation(
            {
                "role": role,
                "content": content,
                "confirmation_id": confirmation_id,
                "confirmation_event": confirmation_event,
            }
        )

    def _append_conversation(self, entry):
        """確認・取り消しの発言1行を会話原文へ追記する。失敗したら HistoryError を、成功したら None を返す。

        利用者の入力は speaker が user、CLI が表示した質問・問い合わせは system として記録する（MVP19）。
        """
        if not self.history_path and self.event_log is None:
            return None
        is_user = entry.get("role") == "user"
        speaker = sources.SPEAKER_USER if is_user else sources.SPEAKER_SYSTEM
        uttered_at = (self.input_received_at or sources.now_iso()) if is_user else sources.now_iso()
        line = self._stamp(entry, speaker, uttered_at)
        try:
            self._write_conversation([line])
        except HistoryError as e:
            if e.partial:
                self.write_blocked = str(e)
            return e
        return None

    def _stamp(self, entry, speaker, uttered_at):
        """会話原文へ書く1行に出典の項目（発言 ID・セッション・ターン・発言者・日時・プロジェクト・取り込み元）を付ける。"""
        self.conversation_seq += 1
        return sources.stamp(
            entry,
            session_id=self.session_id,
            seq=self.conversation_seq,
            turn=self.turn,
            speaker=speaker,
            uttered_at=uttered_at,
            recorded_at=sources.now_iso(),
            project=self.project,
            member_id=self.member_id,
        )

    def _with_utterance(self, record):
        """記憶の1件に、根拠にした発言の ID を付ける。会話原文に保存できた発言が無ければ付けない。"""
        if not self.current_utterance_id:
            return record
        return {**record, "utterance_id": self.current_utterance_id}

    def _recover_confirmations(self):
        """前回の起動で終わらなかった確認を片付ける。Claude は呼ばない。

        変更計画を書いた確認は、現在値が計画の実行後なら残りを実行して applied、実行前なら failed にする。
        回答・承認の途中で終わった確認は、続きを行わないことを expired として記録する。
        """
        for confirmation_id in confirmation_ids(self.confirmations):
            events = events_of(self.confirmations, confirmation_id)
            stage = progress(events)
            pending_id = events[0]["pending_id"]
            if stage == "committed":
                plan = [e for e in events if e["event"] == EVENT_COMMIT][-1]["plan"]
                result, self.memory_state, self.memory_pending = reconcile(
                    confirmation_id,
                    plan,
                    self.memory_state,
                    self.memory_pending,
                    self.memory_state_path,
                    self.memory_history_path,
                    self.memory_pending_path,
                )
                self._log(result, confirmation_id, pending_id, recovered=True)
                done = "続きを実行して反映しました" if result == EVENT_APPLIED else "反映されていなかったため、実行しませんでした"
                self.startup_messages.append(f"{confirmation_id}（{pending_id}）: 前回途中で止まった変更を確認し、{done}")
            elif stage == "open" and presentation(events) == "not_presented":
                # 質問を決めただけで、出力処理が正常に終わった記録が無い
                self._log(EVENT_EXPIRED, confirmation_id, pending_id, reason="質問を表示した記録が無いまま終わったため、続きを行いません")
                self.startup_messages.append(
                    f"{confirmation_id}（{pending_id}）: 前回の確認は質問を表示した記録が無いまま終わったため、続きは行いません（保留のままです）"
                )
            elif stage == "open":
                self._log(EVENT_EXPIRED, confirmation_id, pending_id, reason="再起動を挟んだため、続きを行いません")
                self.startup_messages.append(
                    f"{confirmation_id}（{pending_id}）: 前回の確認は完了していないため、続きは行いません（保留のままです）"
                )

    def confirmation_attempts(self, pending_id):
        """その保留について、質問の出力処理が正常に終わった確認の回数と、最後に判断した結果（無ければ None）。

        prepared だけの確認（表示していない・表示できなかった）と、表示の成功が分からない旧形式の確認は数えない。
        """
        events = [e for e in self.confirmations if e["pending_id"] == pending_id]
        presented = [
            confirmation_id
            for confirmation_id in confirmation_ids(events)
            if presentation(events_of(events, confirmation_id)) in ("presented", "legacy_presented")
        ]
        judged = [e for e in events if e["event"] == EVENT_JUDGED]
        last = None
        if judged:
            last = judged[-1]["outcome"] if judged[-1].get("accepted") else "rejected"
        return len(presented), last

    def pending_overview(self):
        """未解決の保留ごとに、(保留, 確認できない理由か None, 確認した回数, 前回の判断) を返す。"""
        return [
            (p, resolution_problem(p, self.memory_state), *self.confirmation_attempts(p["id"]))
            for p in self.visible_pending()
        ]

    def pending_details(self, pending_id):
        """保留1つと、その確認ログのイベントを返す。保留が無ければ ConfirmationError。"""
        pending = self._own_pending(pending_id)
        return pending, [e for e in self.confirmations if e["pending_id"] == pending_id]

    def start_confirmation(self, pending_id):
        """保留の確認を準備し、表示する内容を dict で返す。始められなければ ConfirmationError。

        表示する質問を決めて、確認ログへ prepared を書く（書けなければ表示しない）。ここではまだ回答を待たない。
        呼び出し側は質問を出力し、出力処理が正常に終わったときだけ mark_presented を、
        失敗したときは abandon_prepared を呼ぶ。
        """
        if self.prepared_confirmation:
            # 前の準備が出力されないまま残っていれば、表示しなかったものとして閉じる
            self.abandon_prepared("出力されないまま、次の確認が始められました")
        if self.prepared_revert:
            self.abandon_prepared_revert("出力されないまま、確認が始められました")
        if self.awaiting_revert:
            raise ConfirmationError("取り消しの承認を待っているため、確認できません")
        if not self.memory_confirmations_path or not self.memory_state_path or not self.memory_pending_path:
            raise ConfirmationError("確認ログ・長期状態・長期保留の保存先が設定されていないため、確認できません")
        if self.write_blocked:
            raise ConfirmationError(f"長期状態の書き込みを停止しているため、確認できません（{self.write_blocked}）。再起動してください")
        if not PENDING_ID_PATTERN.fullmatch(pending_id or ""):
            raise ConfirmationError(f"保留の ID の形式が不正です: {pending_id}（例: /confirm p001）")
        if self.history_path:
            try:
                # 会話原文に途中までの行などが残っていれば、その後ろに確認の記録を足さない
                load_history(self.history_path)
            except HistoryError as e:
                raise ConfirmationError(f"会話原文が読めないため、確認できません（{e}）") from e
        pending = self._own_pending(pending_id)
        problem = resolution_problem(pending, self.memory_state)
        if problem:
            raise ConfirmationError(f"{pending_id} は確認できません: {problem}")
        question, source = choose_question(pending)
        current = find_item(self.memory_state, pending["subject"], pending["target_key"])
        confirmation_id = next_confirmation_id(self.confirmations)
        self._log(
            EVENT_PREPARED,
            confirmation_id,
            pending_id,
            subject=pending["subject"],
            target_key=pending["target_key"],
            current=dict(current),
            proposed_value=pending["proposed_value"],
            pending_evidence=pending["evidence"],
            # 生成された質問（保留を作ったときのAIの質問）と、実際に表示した質問を分けて残す
            generated_question=pending.get("confirmation_question"),
            generated_at=pending["created_at"],
            question=question,
            question_source=source,
        )
        self.prepared_confirmation = {
            "confirmation_id": confirmation_id,
            "pending_id": pending_id,
            "question": question,
            "question_source": source,
            "current": dict(current),
        }
        return {
            "confirmation_id": confirmation_id,
            "pending": pending,
            "current": current,
            "question": question,
            "question_source": source,
            # 今回の確認は、出力に成功すれば何回目になるか
            "attempt": self.confirmation_attempts(pending_id)[0] + 1,
        }

    def mark_presented(self, confirmation_id):
        """質問の出力処理が正常に終わったあとに呼ぶ。presented を書き、会話原文へ残し、回答待ちにする。

        警告メッセージを返す。presented を書けない、または会話原文に質問を保存できなければ
        ConfirmationError で、回答待ちにしない（記録の揃っていない質問に、次の入力を結び付けないため）。
        presented は出力処理が終わったことだけを表し、ユーザーが読んだことは表さない。
        """
        prepared = self.prepared_confirmation
        if prepared is None or prepared["confirmation_id"] != confirmation_id:
            raise ConfirmationError(f"表示を記録する確認 {confirmation_id} が準備されていません")
        self.prepared_confirmation = None
        pending_id = prepared["pending_id"]
        try:
            self._log(
                EVENT_PRESENTED,
                confirmation_id,
                pending_id,
                question=prepared["question"],
                question_source=prepared["question_source"],
            )
        except ConfirmationError as e:
            raise ConfirmationError(f"質問を表示したことを記録できなかったため、確認を中止しました（{e}）") from e
        error = self._save_conversation("assistant", prepared["question"], confirmation_id, EVENT_PRESENTED)
        if error:
            # presented は残る（出力処理は終わっている）。確認はここで閉じ、回答待ちにしない
            self.cancel_confirmation_quietly(
                {"confirmation_id": confirmation_id, "pending_id": pending_id},
                f"会話原文に質問を保存できませんでした: {error}",
            )
            raise ConfirmationError(f"会話原文に質問を保存できなかったため、確認を中止しました（{error}）") from error
        self.messages.append({"role": "assistant", "content": prepared["question"]})
        self.active_confirmation = {k: prepared[k] for k in ("confirmation_id", "pending_id", "question", "current")}
        return []

    def abandon_prepared(self, reason):
        """準備した質問を出力できなかったときに呼ぶ。回答待ちにせず、取り消しを記録し、警告メッセージを返す。"""
        prepared = self.prepared_confirmation
        self.prepared_confirmation = None
        if prepared is None:
            return []
        try:
            self._log(EVENT_CANCELLED, prepared["confirmation_id"], prepared["pending_id"], reason=reason)
        except ConfirmationError as e:
            # 書けなくても、prepared だけが残り、次の起動時に expired になる
            return [str(e)]
        return []

    def cancel_confirmation(self, reason):
        """回答・承認を待っている確認を取り消し、警告メッセージを返す。待っていなければ何もしない。"""
        warnings = self.abandon_prepared(reason)
        waiting = self.active_confirmation or self.awaiting_approval
        self.active_confirmation = None
        self.awaiting_approval = None
        if not waiting:
            return warnings
        try:
            self._log(EVENT_CANCELLED, waiting["confirmation_id"], waiting["pending_id"], reason=reason)
        except ConfirmationError as e:
            return [str(e)]
        return []

    def _fresh_problem(self, waiting):
        """反映する直前に、保留と現在値が確認を始めたときのままかを確かめる。問題が無ければ None。"""
        pending = self._pending(waiting["pending_id"])
        if pending is None:
            return f"保留 {waiting['pending_id']} がありません"
        problem = resolution_problem(pending, self.memory_state)
        if problem:
            return problem
        current = find_item(self.memory_state, pending["subject"], pending["target_key"])
        if snapshot(current) != snapshot(waiting["current"]):
            return f"確認を始めた後に {pending['subject']}.{pending['target_key']} が変わっています"
        try:
            # このセッションの外でファイルが書き換えられていたら、古い内容で上書きしない
            if load_memory_state(self.memory_state_path) != self.memory_state:
                return "長期状態ファイルが、確認を始めた後にこのセッションの外で変更されています"
            if load_memory_pending(self.memory_pending_path) != self.memory_pending:
                return "長期保留ファイルが、確認を始めた後にこのセッションの外で変更されています"
        except StructuredMemoryError as e:
            return f"ファイルを確かめられません: {e}"
        return None

    def answer_confirmation(self, user_text):
        """表示した質問への回答をLLMに判断させ、検証して、ConfirmationResult を返す。

        共存は検証を通れば実行する。置換は実行せず、y/N の承認を待つ（approve へ）。
        不明・検証失敗・呼び出し失敗では何も変えない。回答ではないと判断したら確認を閉じる
        （呼び出し側は、その入力を通常の会話として処理する）。
        この回答は通常の記憶抽出に渡さない（同じ発言で二重に更新しないため）。
        回答は判断の前に会話原文へ保存し、保存できなければ判断せずに確認を閉じる
        （not_an_answer で通常のターンへ回すときも、この保存を使い、二重に書かない）。
        """
        waiting = self.active_confirmation
        self.active_confirmation = None
        confirmation_id, pending_id, question = waiting["confirmation_id"], waiting["pending_id"], waiting["question"]
        error = self._save_conversation("user", user_text, confirmation_id, "answer")
        if error:
            self.cancel_confirmation_quietly(waiting, f"回答を会話原文に保存できませんでした: {error}")
            return ConfirmationResult(
                CONFIRMATION_FAILED,
                confirmation_id,
                pending_id,
                reason=f"回答を会話原文に保存できなかったため、確認を中止しました（{error}）",
            )
        self.messages.append({"role": "user", "content": user_text})
        pending = self._pending(pending_id)
        current = find_item(self.memory_state, pending["subject"], pending["target_key"])
        record = {"answer": user_text, "llm_model": getattr(self.llm, "model", None)}
        judgment = None
        problem = None
        try:
            raw = self.llm.judge_confirmation(pending, current, question, user_text)
        except LLMError as e:
            raw = None
            problem = f"確認の判断を得られませんでした: {e}"
        except KeyboardInterrupt:
            self.cancel_confirmation_quietly(waiting, "回答の判断を中断しました")
            raise
        record["llm_output"] = raw
        if raw is not None:
            try:
                judgment, record["recovered"] = parse_judgment(raw)
            except ConfirmationError as e:
                problem = str(e)
        record["judgment"] = judgment
        if judgment is not None and problem is None:
            problem = judgment_problem(judgment, pending, user_text)
        outcome = judgment["outcome"] if judgment is not None and problem is None else None
        plan = None
        if outcome in (OUTCOME_COEXIST, OUTCOME_REPLACE):
            problem = self._fresh_problem(waiting)
            if problem is None:
                try:
                    plan = plan_resolution(outcome, pending, self.memory_state, timestamp_now(), self._history())
                except StructuredMemoryError as e:
                    problem = str(e)
            if problem:
                outcome = None
        result = ConfirmationResult(CONFIRMATION_REJECTED, confirmation_id, pending_id, reason=problem)
        try:
            self._log(
                EVENT_JUDGED,
                confirmation_id,
                pending_id,
                **record,
                accepted=problem is None,
                rejection_reason=problem,
                outcome=outcome,
                plan=plan,
            )
        except ConfirmationError as e:
            return ConfirmationResult(CONFIRMATION_FAILED, confirmation_id, pending_id, reason=str(e))
        if raw is None:
            result.status = CONFIRMATION_FAILED

        if outcome == OUTCOME_NOT_AN_ANSWER:
            # この入力は通常のターンとして処理する（会話原文には保存済み）
            return ConfirmationResult(CONFIRMATION_NOT_AN_ANSWER, confirmation_id, pending_id)
        if outcome == OUTCOME_UNRESOLVED:
            result.status = CONFIRMATION_KEPT
            result.withdrawn = judgment.get("new_statement_status") == NEW_STATEMENT_WITHDRAWN
        elif outcome == OUTCOME_COEXIST:
            return self._commit(confirmation_id, pending_id, plan, result.warnings)
        elif outcome == OUTCOME_REPLACE:
            code = self._new_code()
            prompt = with_code(approval_prompt(plan), code)
            error = self._save_conversation("assistant", prompt, confirmation_id, "approval_prompt")
            if error:
                self.cancel_confirmation_quietly(waiting, f"変更内容の確認を会話原文に保存できませんでした: {error}")
                result.status = CONFIRMATION_FAILED
                result.reason = f"変更内容の確認を会話原文に保存できなかったため、実行しませんでした（{error}）"
                return result
            self.awaiting_approval = {**waiting, "prompt": prompt, "code": code}
            result.status = CONFIRMATION_AWAITING_APPROVAL
            result.plan = plan
            result.approval_prompt = prompt
        return result

    def cancel_confirmation_quietly(self, waiting, reason):
        try:
            self._log(EVENT_CANCELLED, waiting["confirmation_id"], waiting["pending_id"], reason=reason)
        except ConfirmationError:
            pass

    def approve(self, user_text):
        """置換の実行前の y/N（端末では確認コード）への入力を受け取り、ConfirmationResult を返す。承認の入力のときだけ実行する。

        承認した事実（表示した内容と入力）を確認ログへ書いてから実行する。変更計画は承認した時点の状態で作り直す。
        """
        waiting = self.awaiting_approval
        self.awaiting_approval = None
        confirmation_id, pending_id = waiting["confirmation_id"], waiting["pending_id"]
        approved = approves(user_text, waiting["code"])
        error = self._save_conversation("user", user_text, confirmation_id, EVENT_APPROVAL)
        if error:
            # 承認の入力を残せなければ、approval を書かず、y でも実行しない（再起動後も承認として扱わない）
            self.cancel_confirmation_quietly(waiting, f"承認の入力を会話原文に保存できませんでした: {error}")
            return ConfirmationResult(
                CONFIRMATION_FAILED,
                confirmation_id,
                pending_id,
                reason=f"承認の入力を会話原文に保存できなかったため、実行しませんでした（{error}）",
            )
        warnings = [] if approved else retry_notes(user_text, waiting["code"])
        problem = self._fresh_problem(waiting) if approved else None
        try:
            self._log(
                EVENT_APPROVAL,
                confirmation_id,
                pending_id,
                prompt=waiting["prompt"],
                input=user_text,
                approved=approved,
            )
        except ConfirmationError as e:
            return ConfirmationResult(CONFIRMATION_FAILED, confirmation_id, pending_id, reason=str(e), warnings=warnings)
        if not approved:
            return ConfirmationResult(CONFIRMATION_DECLINED, confirmation_id, pending_id, warnings=warnings)
        if problem is None:
            pending = self._pending(pending_id)
            try:
                plan = plan_resolution(OUTCOME_REPLACE, pending, self.memory_state, timestamp_now(), self._history())
            except StructuredMemoryError as e:
                problem = str(e)
        if problem:
            try:
                self._log(EVENT_FAILED, confirmation_id, pending_id, error=problem)
            except ConfirmationError as e:
                warnings.append(str(e))
            return ConfirmationResult(CONFIRMATION_REJECTED, confirmation_id, pending_id, reason=problem, warnings=warnings)
        return self._commit(confirmation_id, pending_id, plan, warnings)

    def _commit(self, confirmation_id, pending_id, plan, warnings):
        """変更計画を確認ログへ書いてから実行する。途中で失敗したら、その場で1回だけ復旧を試みる。"""
        if self.write_blocked:
            reason = f"長期状態の書き込みを停止しているため、実行しませんでした（{self.write_blocked}）"
            try:
                self._log(EVENT_FAILED, confirmation_id, pending_id, error=reason)
            except ConfirmationError as e:
                warnings.append(str(e))
            return ConfirmationResult(CONFIRMATION_FAILED, confirmation_id, pending_id, reason=reason, warnings=warnings)
        try:
            self._log(EVENT_COMMIT, confirmation_id, pending_id, plan=plan)
        except ConfirmationError as e:
            return ConfirmationResult(CONFIRMATION_FAILED, confirmation_id, pending_id, reason=str(e), warnings=warnings)
        try:
            state, pending = complete_plan(
                confirmation_id,
                plan,
                self.memory_state,
                self.memory_pending,
                self.memory_state_path,
                self.memory_history_path,
                self.memory_pending_path,
            )
        except StructuredMemoryError as e:
            return self._recover_after_failure(confirmation_id, pending_id, plan, e, warnings)
        self.memory_state, self.memory_pending = state, pending
        try:
            self._log(EVENT_APPLIED, confirmation_id, pending_id)
        except ConfirmationError as e:
            warnings.append(f"{e}（変更は反映済みです。次の起動時に確認ログへ記録を補います）")
        return ConfirmationResult(CONFIRMATION_APPLIED, confirmation_id, pending_id, plan=plan, warnings=warnings)

    def _recover_after_failure(self, confirmation_id, pending_id, plan, error, warnings):
        """反映の途中の失敗のあと、ファイルを読み直して片付ける。片付けられなければ長期状態の書き込みを止める。"""
        try:
            state = load_memory_state(self.memory_state_path)
            pending = load_memory_pending(self.memory_pending_path)
            result, state, pending = reconcile(
                confirmation_id,
                plan,
                state,
                pending,
                self.memory_state_path,
                self.memory_history_path,
                self.memory_pending_path,
            )
            self._log(result, confirmation_id, pending_id, recovered=True, error=str(error))
        except StructuredMemoryError as e:
            self.write_blocked = f"{confirmation_id} の反映が途中で止まりました: {e}"
            return ConfirmationResult(
                CONFIRMATION_FAILED,
                confirmation_id,
                pending_id,
                reason=f"{error}。続きも実行できませんでした（{e}）。長期状態の書き込みを停止しました。再起動してください",
                warnings=warnings,
            )
        self.memory_state, self.memory_pending = state, pending
        if result == EVENT_APPLIED:
            warnings.append(f"反映の途中で失敗しましたが、続きを実行して反映しました: {error}")
            return ConfirmationResult(CONFIRMATION_APPLIED, confirmation_id, pending_id, plan=plan, warnings=warnings)
        return ConfirmationResult(CONFIRMATION_FAILED, confirmation_id, pending_id, reason=str(error), warnings=warnings)

    # --- 確定の取り消し ---

    def _revert_ready(self):
        return bool(
            self.memory_reverts_path
            and self.memory_confirmations_path
            and self.memory_state_path
            and self.memory_history_path
            and self.memory_pending_path
        )

    def _revert_log(self, name, revert_id, confirmation_id, **fields):
        """取り消しログへイベントを追記し、追記できたものだけをメモリ上にも持つ。

        一次記憶のイベントを書いた後、取り消しログへ写し終える前に抜けたときは、写しへの書き込みの失敗と同じに扱い、
        このセッションでは長期状態を書き換えない（_append_decisions と同じ）。
        """
        before = self._event_seq()
        try:
            return self._revert_log_mirrored(name, revert_id, confirmation_id, **fields)
        except BaseException:
            if self._event_written_since(before) and not self.write_blocked:
                self.write_blocked = mirror_interrupted("取り消しログ")
            raise

    def _revert_log_mirrored(self, name, revert_id, confirmation_id, **fields):
        event = {
            "event": name,
            "revert_id": revert_id,
            "target_confirmation_id": confirmation_id,
            "timestamp": timestamp_now(),
            **fields,
        }
        recorded = None
        if self.event_log is not None:
            klass = primary.CLASS_ACT if name == EVENT_APPROVAL else (
                primary.CLASS_TRANSITION if name in (EVENT_COMMIT, EVENT_APPLIED, EVENT_FAILED) else primary.CLASS_SOURCE)
            ext = {"basis": primary.BASIS_HUMAN_APPROVED} if name == EVENT_COMMIT else {}
            try:
                recorded = self.event_log.append(f"{primary.KIND_REVERT}.{name}", klass, event,
                                                 actor={"role": "user" if name == EVENT_APPROVAL else "system"}, ext=ext)
            except primary.EventError as e:
                raise RevertError(f"取り消しの記録を一次記憶へ保存できませんでした: {e}") from e
            event = {**event, **self._mirror(recorded)}
        try:
            append_revert(self.memory_reverts_path, event)
        except PartialWriteError as e:
            # 取り消しログの末尾が壊れている可能性があるので、以後は長期状態を書き換えない
            self.write_blocked = str(e)
            raise RevertError(str(e)) from e
        except RevertError as e:
            if recorded is not None:
                self.write_blocked = f"取り消しログへ記録を写せませんでした（一次記憶には記録済みで、次の起動時に補います）: {e}"
            raise
        self.reverts.append(event)
        return event

    def _revert_log_quietly(self, name, waiting, warnings=None, **fields):
        try:
            self._revert_log(name, waiting["revert_id"], waiting["confirmation_id"], **fields)
        except RevertError as e:
            if warnings is not None:
                warnings.append(str(e))

    def _recover_reverts(self):
        """前回の起動で終わらなかった取り消しを片付ける。Claude は呼ばない。

        変更計画を書いた取り消しは、現在値の全体が計画の実行後なら残りを実行して applied、実行前なら failed にする。
        表示・承認の途中で終わった取り消しは、続きを行わないことを expired として記録する。
        """
        for revert_id in revert_ids(self.reverts):
            events = revert_events_of(self.reverts, revert_id)
            stage = revert_progress(events)
            confirmation_id = events[0]["target_confirmation_id"]
            if stage == "committed":
                plan = [e for e in events if e["event"] == EVENT_COMMIT][-1]["plan"]
                result, self.memory_state, self.memory_pending = reconcile_revert(
                    plan,
                    self.memory_state,
                    self.memory_pending,
                    self.memory_state_path,
                    self.memory_history_path,
                    self.memory_pending_path,
                )
                self._revert_log(result, revert_id, confirmation_id, recovered=True)
                done = "続きを実行して取り消しました" if result == EVENT_APPLIED else "反映されていなかったため、取り消しませんでした"
                self.startup_messages.append(f"{revert_id}（確認 {confirmation_id} の取り消し）: 前回途中で止まった取り消しを確認し、{done}")
            elif stage == "open":
                if any(e["event"] == EVENT_PRESENTED for e in events):
                    reason = "再起動を挟んだため、続きを行いません"
                else:
                    reason = "変更内容を表示した記録が無いまま終わったため、続きを行いません"
                self._revert_log(EVENT_EXPIRED, revert_id, confirmation_id, reason=reason)
                self.startup_messages.append(
                    f"{revert_id}（確認 {confirmation_id} の取り消し）: 前回の取り消しは承認の前に終わったため、続きは行いません（{reason}）"
                )

    def revert_overview(self):
        """取り消しの対象になりうる確認ごとに、(確認 ID, 確認の変更計画, 取り消せない理由か None) を返す。"""
        if not self._revert_ready():
            raise RevertError("取り消しログ・確認ログ・長期状態・変更履歴・長期保留の保存先が設定されていないため、取り消せません")
        return revert_candidates(
            self.confirmations, self.reverts, self.memory_state, self._history(), self.memory_pending
        )

    def pending_reverts(self, pending_id):
        """その保留を解決した確認についての、取り消しログのイベント。"""
        confirmation_ids_ = {e["confirmation_id"] for e in self.confirmations if e["pending_id"] == pending_id}
        return [e for e in self.reverts if e["target_confirmation_id"] in confirmation_ids_]

    def _files_problem(self):
        """ファイル上の長期状態・長期保留が、このセッションの持っている内容と同じか。違えば理由を返す。"""
        try:
            if load_memory_state(self.memory_state_path) != self.memory_state:
                return "長期状態ファイルが、このセッションの外で変更されています"
            if load_memory_pending(self.memory_pending_path) != self.memory_pending:
                return "長期保留ファイルが、このセッションの外で変更されています"
        except StructuredMemoryError as e:
            return f"ファイルを確かめられません: {e}"
        return None

    def _plan_revert(self, revert_id, confirmation_id):
        """取り消しの計画を、今の状態から作る。取り消せなければ RevertError（理由つき）。"""
        problem = self._files_problem()
        if problem:
            raise RevertError(problem)
        try:
            history = self._history()
        except StructuredMemoryError as e:
            raise RevertError(f"変更履歴が読めないため、取り消せません（{e}）") from e
        return plan_revert(
            revert_id,
            confirmation_id,
            self.confirmations,
            self.reverts,
            self.memory_state,
            history,
            self.memory_pending,
            timestamp_now(),
        )

    def start_revert(self, confirmation_id):
        """確認 confirmation_id の取り消しを準備し、表示する内容を dict で返す。始められなければ RevertError。

        取り消せるかを確かめて計画を作り、y/N の文面を決めて、取り消しログへ prepared を書く（書けなければ表示しない）。
        ここではまだ y/N を待たない。呼び出し側は文面を出力し、出力処理が正常に終わったときだけ mark_revert_presented を、
        失敗したときは abandon_prepared_revert を呼ぶ。
        """
        if self.prepared_revert:
            self.abandon_prepared_revert("出力されないまま、次の取り消しが始められました")
        if self.prepared_confirmation:
            self.abandon_prepared("出力されないまま、取り消しが始められました")
        if not self._revert_ready():
            raise RevertError("取り消しログ・確認ログ・長期状態・変更履歴・長期保留の保存先が設定されていないため、取り消せません")
        if self.write_blocked:
            raise RevertError(f"長期状態の書き込みを停止しているため、取り消せません（{self.write_blocked}）。再起動してください")
        if self.active_confirmation or self.awaiting_approval or self.awaiting_revert:
            raise RevertError("ほかの確認・取り消しの途中のため、取り消せません")
        if not CONFIRMATION_ID_PATTERN.fullmatch(confirmation_id or ""):
            raise RevertError(f"確認の ID の形式が不正です: {confirmation_id}（例: /revert c001）。一覧は /revert")
        if self.history_path:
            try:
                # 会話原文に途中までの行などが残っていれば、その後ろに取り消しの記録を足さない
                load_history(self.history_path)
            except HistoryError as e:
                raise RevertError(f"会話原文が読めないため、取り消せません（{e}）") from e
        revert_id = next_revert_id(self.reverts)
        plan, code = self._plan_revert(revert_id, confirmation_id), self._new_code()
        prompt = with_code(revert_prompt(plan), code)
        self._revert_log(EVENT_PREPARED, revert_id, confirmation_id, plan=plan, prompt=prompt)
        self.prepared_revert = {"revert_id": revert_id, "confirmation_id": confirmation_id, "prompt": prompt, "code": code}
        return {"revert_id": revert_id, "confirmation_id": confirmation_id, "plan": plan, "prompt": prompt}

    def mark_revert_presented(self, revert_id):
        """y/N の文面の出力処理が正常に終わったあとに呼ぶ。presented を書き、会話原文へ残し、y/N 待ちにする。

        presented を書けない、または会話原文に文面を保存できなければ RevertError で、y/N を待たない。
        """
        prepared = self.prepared_revert
        if prepared is None or prepared["revert_id"] != revert_id:
            raise RevertError(f"表示を記録する取り消し {revert_id} が準備されていません")
        self.prepared_revert = None
        try:
            self._revert_log(EVENT_PRESENTED, revert_id, prepared["confirmation_id"], prompt=prepared["prompt"])
        except RevertError as e:
            raise RevertError(f"変更内容を表示したことを記録できなかったため、取り消しを中止しました（{e}）") from e
        error = self._append_conversation(
            {"role": "assistant", "content": prepared["prompt"], "revert_id": revert_id, "revert_event": EVENT_PRESENTED}
        )
        if error:
            self._revert_log_quietly(EVENT_CANCELLED, prepared, reason=f"会話原文に変更内容を保存できませんでした: {error}")
            raise RevertError(f"会話原文に変更内容を保存できなかったため、取り消しを中止しました（{error}）") from error
        self.awaiting_revert = dict(prepared)

    def abandon_prepared_revert(self, reason):
        """準備した文面を出力できなかったときに呼ぶ。y/N を待たず、取り消しを記録し、警告メッセージを返す。"""
        prepared = self.prepared_revert
        self.prepared_revert = None
        if prepared is None:
            return []
        warnings = []
        # 書けなくても、prepared だけが残り、次の起動時に expired になる
        self._revert_log_quietly(EVENT_CANCELLED, prepared, warnings, reason=reason)
        return warnings

    def cancel_revert(self, reason):
        """y/N を待っている取り消しを、実行せずに閉じる。警告メッセージを返す。待っていなければ何もしない。"""
        warnings = self.abandon_prepared_revert(reason)
        waiting = self.awaiting_revert
        self.awaiting_revert = None
        if waiting:
            self._revert_log_quietly(EVENT_CANCELLED, waiting, warnings, reason=reason)
        return warnings

    def approve_revert(self, user_text):
        """取り消しの y/N（端末では確認コード）への入力を受け取り、RevertResult を返す。承認の入力のときだけ実行する。

        入力は会話原文に保存できたときだけ使う（保存できなければ y でも実行しない）。
        承認なら、今の状態から計画を作り直し、表示した文面と同じ内容になるときだけ、承認を書いてから実行する。
        """
        waiting = self.awaiting_revert
        self.awaiting_revert = None
        revert_id, confirmation_id = waiting["revert_id"], waiting["confirmation_id"]
        approved = approves(user_text, waiting["code"])
        error = self._append_conversation(
            {"role": "user", "content": user_text, "revert_id": revert_id, "revert_event": EVENT_APPROVAL}
        )
        if error:
            # 承認の入力を残せなければ、approval を書かず、y でも実行しない（再起動後も承認として扱わない）
            self._revert_log_quietly(EVENT_CANCELLED, waiting, reason=f"承認の入力を会話原文に保存できませんでした: {error}")
            return RevertResult(
                CONFIRMATION_FAILED,
                revert_id,
                confirmation_id,
                reason=f"承認の入力を会話原文に保存できなかったため、取り消しませんでした（{error}）",
            )
        warnings = []
        plan = None
        problem = None
        if approved:
            try:
                plan = self._plan_revert(revert_id, confirmation_id)
            except StructuredMemoryError as e:
                problem = str(e)
            else:
                if with_code(revert_prompt(plan), waiting["code"]) != waiting["prompt"]:
                    problem = "変更内容を表示した後に状態が変わったため、表示した内容のとおりには取り消せません"
        try:
            self._revert_log(EVENT_APPROVAL, revert_id, confirmation_id, prompt=waiting["prompt"], input=user_text, approved=approved)
        except RevertError as e:
            return RevertResult(CONFIRMATION_FAILED, revert_id, confirmation_id, reason=str(e))
        if not approved:
            return RevertResult(CONFIRMATION_DECLINED, revert_id, confirmation_id, warnings=retry_notes(user_text, waiting["code"]))
        if problem:
            self._revert_log_quietly(EVENT_FAILED, waiting, warnings, error=problem)
            return RevertResult(CONFIRMATION_REJECTED, revert_id, confirmation_id, reason=problem, warnings=warnings)
        return self._commit_revert(revert_id, confirmation_id, plan, warnings)

    def _commit_revert(self, revert_id, confirmation_id, plan, warnings):
        """取り消しの計画を取り消しログへ書いてから実行する。途中で失敗したら、その場で1回だけ復旧を試みる。"""
        waiting = {"revert_id": revert_id, "confirmation_id": confirmation_id}
        if self.write_blocked:
            reason = f"長期状態の書き込みを停止しているため、取り消しませんでした（{self.write_blocked}）"
            self._revert_log_quietly(EVENT_FAILED, waiting, warnings, error=reason)
            return RevertResult(CONFIRMATION_FAILED, revert_id, confirmation_id, reason=reason, warnings=warnings)
        try:
            self._revert_log(EVENT_COMMIT, revert_id, confirmation_id, plan=plan)
        except RevertError as e:
            return RevertResult(CONFIRMATION_FAILED, revert_id, confirmation_id, reason=str(e), warnings=warnings)
        try:
            state, pending = complete_revert(
                plan,
                self.memory_state,
                self.memory_pending,
                self.memory_state_path,
                self.memory_history_path,
                self.memory_pending_path,
            )
        except StructuredMemoryError as e:
            return self._recover_revert_after_failure(revert_id, confirmation_id, plan, e, warnings)
        self.memory_state, self.memory_pending = state, pending
        try:
            self._revert_log(EVENT_APPLIED, revert_id, confirmation_id)
        except RevertError as e:
            warnings.append(f"{e}（取り消しは反映済みです。次の起動時に取り消しログへ記録を補います）")
        return RevertResult(CONFIRMATION_APPLIED, revert_id, confirmation_id, plan=plan, warnings=warnings)

    def _recover_revert_after_failure(self, revert_id, confirmation_id, plan, error, warnings):
        """取り消しの途中の失敗のあと、ファイルを読み直して片付ける。片付けられなければ長期状態の書き込みを止める。"""
        try:
            state = load_memory_state(self.memory_state_path)
            pending = load_memory_pending(self.memory_pending_path)
            result, state, pending = reconcile_revert(
                plan,
                state,
                pending,
                self.memory_state_path,
                self.memory_history_path,
                self.memory_pending_path,
            )
            self._revert_log(result, revert_id, confirmation_id, recovered=True, error=str(error))
        except StructuredMemoryError as e:
            self.write_blocked = f"{revert_id} の取り消しが途中で止まりました: {e}"
            return RevertResult(
                CONFIRMATION_FAILED,
                revert_id,
                confirmation_id,
                reason=f"{error}。続きも実行できませんでした（{e}）。長期状態の書き込みを停止しました。再起動してください",
                warnings=warnings,
            )
        self.memory_state, self.memory_pending = state, pending
        if result == EVENT_APPLIED:
            warnings.append(f"取り消しの途中で失敗しましたが、続きを実行して取り消しました: {error}")
            return RevertResult(CONFIRMATION_APPLIED, revert_id, confirmation_id, plan=plan, warnings=warnings)
        return RevertResult(CONFIRMATION_FAILED, revert_id, confirmation_id, reason=str(error), warnings=warnings)

    def _with_confirmation_texts(self, events):
        """変更履歴のイベントに、確認ログから質問・回答・承認の原文を付けたコピーを返す（回答AIに渡すため）。

        取り消し（revert）のイベントは confirmation_id を持たないので、取り消した確認の質問・回答は付かない。
        代わりに、取り消しログから取り消しの承認の入力を付ける。
        """
        texts = {}
        # 完全性を確かめられない確認ログ・取り消しログの原文は、付けない
        for event in ([] if "confirmations" in self.withheld else self.confirmations):
            entry = texts.setdefault(event["confirmation_id"], {})
            if event["event"] == EVENT_PRESENTED:
                entry["confirmation_question"] = event.get("question")
            elif event["event"] == EVENT_JUDGED:
                entry["confirmation_answer"] = event.get("answer")
            elif event["event"] == EVENT_APPROVAL and event.get("approved"):
                entry["approval_input"] = event.get("input")
        revert_inputs = {
            event["revert_id"]: event.get("input")
            for event in ([] if "reverts" in self.withheld else self.reverts)
            if event["event"] == EVENT_APPROVAL and event.get("approved")
        }
        result = []
        for event in events:
            event = {**event, **texts.get(event.get("confirmation_id"), {})}
            if event.get("revert_id") in revert_inputs:
                event["revert_approval_input"] = revert_inputs[event["revert_id"]]
            result.append(event)
        return result

    def retrieve(self, user_text):
        """_retrieve の結果に、現在のプロジェクトの判断（decision_context）を付けて返す（MVP16）。

        判断の記憶のうち有効な判断は検索によらず渡す。終了・変更された判断は、このターンの検索語でも探す。
        """
        result = self._retrieve(user_text)
        if self.decision_path:
            queries = [q for queries, _ in result.search_log for q in queries]
            queries += [q for queries, _ in result.memory_history_log for q in queries]
            result.decisions = self.decision_context(queries, self._other_records(result.memories))
            if result.decisions["status"] == "withheld":
                result.warnings.append("判断の記憶は、完全性を確かめられないため、回答 AI へ渡していません")
            elif result.decisions["status"] != "available":
                result.warnings.append(f"判断の記憶を参照できませんでした: {self.decision_problem}")
        return result

    def _retrieve(self, user_text):
        """ユーザー発話に答えるために必要な長期記憶と2つの変更履歴を検索し、Retrieval を返す。

        どれを検索するかと検索語はLLMに1回の検索プランで考えさせ、検索と回数の制御はここで行う。
        発話の意味はここでは解釈しない。
        長期記憶は、従来の記憶と構造化した現在値・保留を同じ検索語で検索し、
        どれも0件なら1回だけ検索語を変えて再検索する。変更履歴の検索はそれぞれ1回だけ。
        構造化した長期記憶の検索は、関係する属性（subject と番号の無い key）を見つけるためのもので、
        現在値・保留・長期記憶の変更履歴のどれかでヒットした属性について、その属性の現在値と未解決の保留を集め、
        長期記憶の変更履歴の検索が必要なターンでは、その属性の変更履歴を検索語によらず古い順に集める（_expand_history）。
        失敗しても例外にはせず、警告として返す（会話本体を止めないため）。

        MVP14:
        - 現在値と未解決の保留から属性一覧（識別子だけ）を作り、MAX_CATALOG_ATTRIBUTES 以下なら検索プランナーへ渡す。
          プランナーが attributes で選んだ識別子は一覧と完全一致で照らし合わせ（resolve_attribute）、
          一致したものだけを、検索でヒットした属性より前に、属性単位で集める起点にする。
        - R4: 長期記憶の検索語のうち、現在値には一致せず、保留か変更履歴に一致した語がある属性は、
          プランナーが変更履歴を不要と判断していても、その属性の変更履歴を渡す（_non_current_attributes）。
        - 範囲ごとの検索の状態を status にまとめる（_retrieval_status）。
        """
        result = Retrieval()
        events = []
        # 読めなかった変更履歴を「記録が無い」として扱わないよう、読めたかどうかを区別する
        events_loaded = False
        if self.working_memory_history_path and "working_memory_history" not in self.withheld:
            try:
                events = load_working_memory_history(self.working_memory_history_path)
                events_loaded = True
            except WorkingMemoryError as e:
                result.warnings.append(str(e))
        memory_events = []
        memory_events_loaded = False
        if self.memory_history_path and "memory_history" not in self.withheld:
            try:
                memory_events = load_memory_history(self.memory_history_path)
                memory_events_loaded = True
            except StructuredMemoryError as e:
                result.warnings.append(str(e))
        # 解決済みの保留は回答AIへ渡さない（解決の結果は現在値と変更履歴にある）
        # MVP22: このセッションのプロジェクトの保留だけ（別のプロジェクトの保留を、検索プランナー・回答 AI へ渡さない）
        # 完全性を確かめられない層（withheld）は、検索計画・検索・回答 AI のどれにも使わない（無いこととは区別して伝える）
        pending_items = self._usable_pending()
        memories, result.memory_scope = self.visible_memories()
        if "memories" in self.withheld:
            memories = []
        state = self._usable_state()
        working_memory = self.usable_working_memory()
        catalog = attribute_catalog(state, pending_items)
        provided = len(catalog) <= MAX_CATALOG_ATTRIBUTES
        result.attribute_list = {
            "attributes": catalog if provided else [],
            "total": len(catalog),
            "provided": provided,
            "limit": MAX_CATALOG_ATTRIBUTES,
        }
        result.attribute_list["chars"] = len(format_attribute_list(result.attribute_list))
        facts = {
            "events_loaded": events_loaded,
            "events": events,
            "memory_events_loaded": memory_events_loaded,
            "memory_events": memory_events,
            "pending_items": pending_items,
            "visible_memories": memories,
            "state": state,
        }
        has_long_term = bool(memories or state or pending_items or self._has_decisions())
        if not has_long_term and not events and not memory_events:
            # 検索できるものが無い（読めなかったものは unavailable として伝える）。検索の対象の層を、完全性を確かめられずに
            # 使わなかったときは、「検索できる記憶が保存されていない」（skipped）とは伝えない
            nothing = "withheld" if any(kind in self.withheld for kind in SEARCHED_LAYERS) else "skipped"
            result.status = self._retrieval_status(result, nothing, facts)
            return result
        tried = []
        found_pending = []
        history_hits = None  # 長期記憶の変更履歴を検索したターンだけ、ヒットしたイベント（順位順）
        history_queries = []
        chosen = []  # 属性一覧から選ばれ、一覧と完全一致した属性（選ばれた順）
        auto = []  # R4: 現在値には一致せず、保留か変更履歴に一致した検索語がある属性
        evidence = set()  # 検索語が現在値か保留に一致した属性（件数の上限を付けずに調べる）
        search = "not_needed"
        for round_number in range(MAX_ROUNDS):
            try:
                plan = parse_plan(
                    self.llm.plan_search(user_text, tried, working_memory, result.attribute_list)
                )
            except (LLMError, SearchPlanError) as e:
                result.warnings.append(f"記憶を検索できませんでした: {e}")
                search = "failed" if round_number == 0 else "retry_failed"
                break
            result.ignored_attributes += plan.ignored_attributes
            # 一覧を渡さなかったとき（上限超え）も、実際の一覧との完全一致だけを認める
            for identifier in plan.attributes:
                attribute, reason = resolve_attribute(identifier, catalog)
                if attribute is None:
                    result.rejected_attributes.append((identifier, reason))
                elif attribute in chosen:
                    continue
                elif len(chosen) < MAX_ATTRIBUTES:
                    chosen.append(attribute)
                else:
                    result.ignored_attributes.append(identifier)
            if round_number == 0 and (
                plan.queries or plan.attributes or plan.history_queries or plan.memory_history_queries
            ):
                search = "done"
            if round_number == 0 and plan.history_queries:
                found = search_working_memory_history(events, plan.history_queries)
                result.history_events.extend(found)
                # 読めなかった変更履歴は「0件」ではない
                result.history_log.append((plan.history_queries, len(found) if events_loaded else None))
                facts["working_memory_history_total"] = len(
                    matching_records(events, plan.history_queries, HISTORY_SEARCH_KEYS)
                )
            if round_number == 0 and plan.memory_history_queries:
                history_queries = plan.memory_history_queries
                history_hits = rank_memory_history(memory_events, history_queries)
                result.memory_history_log.append(
                    (history_queries, len(history_hits) if memory_events_loaded else None)
                )
            used = {normalize(q) for q in tried}
            queries = [q for q in plan.queries if normalize(q) not in used]
            if not queries or not has_long_term:
                # 長期記憶は不要という判断か、使用済みの検索語しか出てこなかったか、検索する長期記憶が無い
                break
            found = search_memories(memories, queries)
            found_state = search_memory_state(state, queries)
            found_pending = search_memory_pending(pending_items, queries)
            auto = self._non_current_attributes(queries, pending_items, memory_events, state)
            evidence = {
                attribute_of(item["subject"], item["key"])
                for item in matching_records(state, queries, STATE_SEARCH_KEYS)
            } | {
                attribute
                for pending in matching_records(pending_items, queries, PENDING_SEARCH_KEYS)
                for attribute in pending_attributes(pending)
            }
            result.search_log.append((queries, len(found) + len(found_state)))
            facts["memories_total"] = len(matching_records(memories, queries, MEMORY_SEARCH_KEYS))
            # 属性を選んだ、または変更履歴だけに一致した（R4）ときも、検索語を変えて探し直す必要はない
            if found or found_state or found_pending or chosen or auto:
                result.memories.extend(found)
                result.memory_state.extend(found_state)
                break
            tried += queries
        result.selected_attributes = list(chosen)
        if result.search_log:
            last_queries = result.search_log[-1][0]
            result.query_attributes = list(
                dict.fromkeys(
                    [
                        attribute_of(item["subject"], item["key"])
                        for item in search_memory_state(state, last_queries, EXTRACTION_MAX_VALUE_ATTRIBUTES)
                    ]
                    + [attribute for pending in found_pending for attribute in pending_attributes(pending)]
                )
            )
        hits = (
            [attribute_of(item["subject"], item["key"]) for item in result.memory_state]
            + [attribute for pending in found_pending for attribute in pending_attributes(pending)]
        )
        # 検索語との一致の順位（現在値、保留、R4、変更履歴の順に、それぞれのヒットの順位順）
        ranked = list(
            dict.fromkeys(
                hits
                + auto
                + [
                    attribute_of(event["subject"], event["key"])
                    for event in history_hits or ()
                    if isinstance(event.get("subject"), str) and isinstance(event.get("key"), str)
                ]
            )
        )
        # 属性の上限（MAX_ATTRIBUTES）と変更履歴の上限（MAX_HISTORY_ATTRIBUTES）で落とす順を決める並び。
        # 選ばれ、検索語にも一致した属性（一致の順位順）→ 検索語で現在値・保留に一致した属性 → R4 の属性 →
        # 選ばれただけの属性（選ばれた順）→ 変更履歴だけに一致した属性。
        # プランナーは一覧の順に、関係の薄い属性まで選ぶことがあるため、選んだだけの属性は検索語に一致した属性の後に置く
        # （上限を超える数が選ばれても、検索語に一致した属性の現在値と変更履歴を落とさない）
        # 「検索語にも一致した」は件数の上限の前で判定する（上限で検索結果から外れた現在値でも、一致は一致）
        matched = [a for a in ranked if a in chosen] + [a for a in chosen if a not in ranked and a in evidence]
        unmatched = [a for a in chosen if a not in matched]
        direct = matched + hits + unmatched
        attributes = list(dict.fromkeys(matched + hits + auto + unmatched + ranked))
        with_history = []
        if (history_hits is not None or auto) and memory_events_loaded:
            # プランナーが変更履歴を必要と判断したら、MVP13 と同じくすべての属性が対象。
            # 不要と判断していても、R4 の属性だけは対象にする（件数の上限と省略の表し方は MVP13 と同じ）
            eligible = None if history_hits is not None else set(auto)
            with_history = self._expand_history(result, memory_events, attributes, eligible)
            if history_hits is None:
                result.auto_history_attributes = list(with_history)
        # 現在値・保留でヒットした属性と、変更履歴を渡す属性。変更履歴だけでヒットし、変更履歴を渡さない属性は含めない
        # （「記憶はどう変わった？」のように属性を特定しない検索語で、無関係な属性の現在値まで渡さないため）
        selected = [a for a in attributes[:MAX_ATTRIBUTES] if a in direct or a in with_history]
        # 同じ属性に値が複数あるとき（home_location と home_location_2）、どれか1つだけで断定しないよう全部渡す。
        # 保留や変更履歴だけでヒットした属性も、その属性の現在値を渡す
        result.memory_state = related_memory_state(state, result.memory_state, selected)
        # 状態として伝える「特定できた属性」は、実際に現在値か保留・変更履歴を渡す属性
        # （検索語で直接ヒットした現在値は、属性の上限を超えても渡る: related_memory_state）。
        # 省いた属性は、一致したのに現在値を1つも渡せなかった属性だけを数える
        passed = [attribute_of(item["subject"], item["key"]) for item in result.memory_state]
        facts["identified"] = list(dict.fromkeys(selected + passed))
        stored = {attribute_of(item["subject"], item["key"]) for item in state}
        facts["omitted_state_attributes"] = len(
            [a for a in dict.fromkeys(direct) if a in stored and a not in facts["identified"]]
        )
        if pending_items and (result.search_log or selected):
            # 回答AIが古い現在値だけで断定しないよう、ヒットした属性につながる保留を一緒に渡す
            result.memory_pending = related_memory_pending(pending_items, selected, found_pending)
            keys = list(dict.fromkeys(item["key"] for item in result.memory_state))
            terms = result.search_log[-1][0] if result.search_log else history_queries
            result.memory_pending_log.append((keys + terms, len(result.memory_pending)))
            linked = {p["id"] for p in pending_items if set(selected).intersection(pending_attributes(p))}
            facts["pending_total"] = len(linked | {p["id"] for p in found_pending})
        facts["long_term_searched"] = bool(
            result.search_log or chosen or result.rejected_attributes or history_hits is not None
        )
        facts["history_attempted"] = history_hits is not None or bool(auto)
        result.status = self._retrieval_status(result, search, facts)
        return result

    def _non_current_attributes(self, queries, pending_items, memory_events, state):
        """R4。検索語ごとに、現在値には一致せず、未解決の保留か変更履歴に一致した属性を、重複なく返す。

        検索語ごとに判定するので、属性一覧からの選択や、別の検索語で現在値にも一致したことでは無効にならない
        （例: 「名古屋」が保留だけに一致すれば、同じ属性の現在値が別の語で見つかっていても対象）。
        件数の上限で現在値の一致を取りこぼさないよう、上限を付けずに一致を調べる。
        """
        found = []
        for query in queries:
            in_state = {
                attribute_of(item["subject"], item["key"])
                for item in matching_records(state, [query], STATE_SEARCH_KEYS)
            }
            elsewhere = [
                attribute
                for pending in matching_records(pending_items, [query], PENDING_SEARCH_KEYS)
                for attribute in pending_attributes(pending)
            ] + [
                attribute_of(event["subject"], event["key"])
                for event in matching_records(memory_events, [query], MEMORY_HISTORY_SEARCH_KEYS)
                if isinstance(event.get("subject"), str) and isinstance(event.get("key"), str)
            ]
            found += [attribute for attribute in elsewhere if attribute not in in_state]
        return list(dict.fromkeys(found))

    def _retrieval_status(self, result, search, facts):
        """範囲（現在値・保留・変更履歴・従来の記憶・作業記憶の変更履歴）ごとの検索の状態をまとめる。

        状態は found / no_match / not_searched / unavailable / none_stored（変更履歴は not_included も）。
        none_stored は、読み込めた（または起動時に読み込み済みの）範囲が本当に空のときだけ使う。
        読み込めなかった範囲は、検索したかどうかによらず unavailable。
        保存先が設定されていない範囲は含めない。値・ファイルパス・例外のメッセージは含めない。
        """
        searched = search in ("done", "retry_failed")
        failed = search == "failed"

        def scope_status(stored, loaded, attempted, count, **omitted):
            if not loaded:
                return {"result": "unavailable"}
            if not stored:
                return {"result": "none_stored"}
            if failed:
                return {"result": "unavailable"}
            if not (searched and attempted):
                return {"result": "not_searched"}
            if count:
                return {"result": "found", "count": count, **{k: v for k, v in omitted.items() if v > 0}}
            return {"result": "no_match"}

        long_term = facts.get("long_term_searched", False)
        scopes = []
        if self.memory_state_path:
            scopes.append(("state", scope_status(
                facts["state"], True, long_term, len(result.memory_state),
                omitted_attributes=facts.get("omitted_state_attributes", 0),
            )))
        if self.memory_pending_path:
            scopes.append(("pending", scope_status(
                facts["pending_items"], True, long_term, len(result.memory_pending),
                omitted=facts.get("pending_total", 0) - len(result.memory_pending),
            )))
        if self.memory_history_path:
            history = result.memory_history_scope or {"attributes": [], "omitted_attributes": 0}
            status = scope_status(
                facts["memory_events"], facts["memory_events_loaded"], facts.get("history_attempted", False),
                len(history["attributes"]), omitted_attributes=history["omitted_attributes"],
            )
            if status["result"] == "no_match" and history["omitted_attributes"]:
                status = {"result": "not_included", "omitted_attributes": history["omitted_attributes"]}
            scopes.append(("history", status))
        if self.memory_path:
            scopes.append(("memories", scope_status(
                facts["visible_memories"], True, bool(result.search_log), len(result.memories),
                omitted=facts.get("memories_total", 0) - len(result.memories),
            )))
        if self.working_memory_history_path:
            scopes.append(("working_memory_history", scope_status(
                facts["events"], facts["events_loaded"], bool(result.history_log), len(result.history_events),
                omitted=facts.get("working_memory_history_total", 0) - len(result.history_events),
            )))
        # 完全性を確かめられず、使わなかった範囲は、withheld（無い・見つからない・読めなかった、のどれとも区別する）
        scopes = [
            (scope, {"result": "withheld", "state": self.withheld[STATUS_SCOPE_LAYERS[scope]]}
             if STATUS_SCOPE_LAYERS[scope] in self.withheld else scope_result)
            for scope, scope_result in scopes
        ]
        status = {"search": search, "scopes": scopes}
        if self.withheld:
            status["withheld"] = self.withheld_report()
        scope_counts = result.memory_scope or {}
        unconfirmed = sum(scope_counts.get(k, 0) for k in ("excluded_unknown", "unverified", "invalid"))
        if self.memory_path and unconfirmed and "memories" not in self.withheld:
            # プロジェクトを確かめられず検索の対象にしなかった記憶の件数（記憶が無いことと区別する。判断 d005）
            status["memories_not_searched"] = unconfirmed
        attribute_list = result.attribute_list
        if self.memory_state_path and attribute_list and attribute_list["total"]:
            status["attribute_list"] = {
                "result": "provided" if attribute_list["provided"] else "not_provided",
                "count": attribute_list["total"],
            }
        if self.memory_state_path and searched and long_term:
            status["attributes"] = [f"{subject}.{key}" for subject, key in facts.get("identified", [])]
        return status

    def _expand_history(self, result, memory_events, attributes, eligible=None):
        """先頭から MAX_ATTRIBUTES 個の属性のうち、変更履歴のあるものを先頭から MAX_HISTORY_ATTRIBUTES 個選び、
        その変更履歴を結果へ入れて、選んだ属性のリストを返す。

        変更履歴は検索語によらず、その属性のイベント（番号付きの key のものも含む）を古い順に集め、
        MAX_ATTRIBUTE_HISTORY_EVENTS を超える分は古いほうを省く。全件を渡したかどうかと、
        変更履歴があるのに渡さなかった属性の数を memory_history_scope に残し、回答AIへ伝える。
        eligible を渡すと、その属性だけを対象にする（ほかの属性は、渡さなかった属性としても数えない）。
        """
        scope = {"attributes": [], "omitted_attributes": 0}
        chosen = []
        for index, attribute in enumerate(attributes):
            if eligible is not None and attribute not in eligible:
                continue
            shown, total = attribute_history(memory_events, attribute, MAX_ATTRIBUTE_HISTORY_EVENTS)
            if not total:
                continue
            if index >= MAX_ATTRIBUTES or len(chosen) >= MAX_HISTORY_ATTRIBUTES:
                scope["omitted_attributes"] += 1
                continue
            chosen.append(attribute)
            subject, key = attribute
            scope["attributes"].append({"subject": subject, "key": key, "shown": len(shown), "total": total})
            result.memory_history_events.extend(self._with_confirmation_texts(shown))
        if scope["attributes"] or scope["omitted_attributes"]:
            result.memory_history_scope = scope
        return chosen

    def recall(self, user_text):
        """retrieve のうち従来の長期記憶の分だけを、(ヒットした記憶, 検索ログ, 警告メッセージ) で返す。"""
        result = self.retrieve(user_text)
        return result.memories, result.search_log, result.warnings

    def send(
        self,
        user_text,
        memories=(),
        history_events=(),
        memory_state=(),
        memory_history_events=(),
        memory_pending=(),
        recorded=False,
        memory_history_scope=None,
        retrieval_status=None,
        decision_context=None,
    ):
        """ユーザー発話を履歴に追加し、LLMへ渡して応答を返す。

        渡すのは作業記憶（常に全項目）、retrieve の結果（memories / history_events /
        memory_state / memory_history_events / memory_pending / memory_history_scope / status）、現在の会話だけ。
        recorded が真なら、その発話は確認の回答として会話と会話原文に追加済みなので、応答だけを追加する。
        """
        early = self.event_log is not None and not recorded
        if not recorded:
            self.messages.append({"role": "user", "content": user_text})
        if early:
            # MVP22: 回答 AI を呼ぶ前に、利用者の発言を記録する（回答の失敗・中断で、発言が原始記録から失われないように）。
            # 記録できなければ、回答 AI を呼ばない
            line = self._stamp(self.messages[-1], sources.SPEAKER_USER, self.input_received_at or sources.now_iso())
            try:
                self._write_conversation([line], extract=True)
            except HistoryError as e:
                self.messages.pop()
                e.reply = None
                raise
        if self.withheld and not (retrieval_status or {}).get("withheld"):
            # 検索の状態を渡さない呼び出しでも、使わなかった層と状態は、必ず回答 AI へ伝える
            retrieval_status = {**(retrieval_status or {}), "withheld": self.withheld_report()}
        try:
            reply = self.llm.complete(
                self.messages,
                memories,
                self.usable_working_memory(),
                history_events,
                memory_state,
                memory_history_events,
                memory_pending,
                memory_history_scope,
                retrieval_status,
                decision_context,
            )
        except Exception:
            # 失敗した発話を残すとuserが連続するため、履歴を元に戻す（会話原文に保存済みの発話は残す）
            if not recorded:
                self.messages.pop()
            self._stage(primary.STAGE_ANSWER, primary.OUTCOME_FAILED)
            raise
        replied_at = sources.now_iso()
        self.messages.append({"role": "assistant", "content": reply})
        if self.history_path or self.event_log is not None:
            # 回答 AI へ渡す self.messages には出典の項目を入れず、会話原文へ書く行にだけ付ける（MVP19）
            lines = []
            if not recorded and not early:
                lines.append(
                    self._stamp(self.messages[-2], sources.SPEAKER_USER, self.input_received_at or replied_at)
                )
            lines.append(self._stamp(self.messages[-1], sources.SPEAKER_ASSISTANT, replied_at))
            try:
                self._write_conversation(lines)
            except HistoryError as e:
                # 応答自体は得られているので、呼び出し側が表示できるように渡す
                e.reply = reply
                raise
        self._stage(primary.STAGE_ANSWER, primary.OUTCOME_DONE)
        return reply

    @_staged(primary.STAGE_MEMORIES)
    def remember(self, user_text):
        """ユーザー発話から長期記憶を抽出して保存し、(保存した記憶, 警告メッセージ) を返す。

        抽出の入力はユーザー発話だけで、assistantの発言は渡さない。
        失敗しても例外にはせず、警告として返す（会話本体を止めないため）。
        """
        if not self.memory_path:
            return [], []
        if self.memory_write_blocked:
            # 完全性を確かめられない層へは、書き足さない（AI も呼ばない）。会話は続けられる
            self._stage_failure = primary.OUTCOME_SKIPPED
            return [], [f"従来の記憶の保存を停止しています（{self.memory_write_blocked}）"]
        try:
            candidates = parse_candidates(self.llm.extract_memories(user_text))
        except (LLMError, MemoryStoreError) as e:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], [f"記憶を抽出できませんでした: {e}"]

        accepted = []
        warnings = []
        # 同じ本文の記憶は、同じプロジェクトの範囲にあるときだけ重複とする（別のプロジェクトの同じ本文で保存を止めない。MVP20）
        own = own_scope(self.project)
        known = {m["text"] for m, scope in zip(self.memories, self.memory_scopes) if scope == own}
        for candidate in candidates:
            reason = rejection_reason(candidate, user_text)
            if reason:
                warnings.append(f"記憶候補を保存しませんでした: {reason}")
                continue
            text = candidate["text"].strip()
            if text in known:
                continue
            known.add(text)
            # originはAIの出力を使わず、ここで決める
            accepted.append(
                {"text": text, "origin": ORIGIN_USER, "evidence": candidate["evidence"]}
            )

        if accepted:
            try:
                # 根拠にした発言の ID（MVP19）と、記憶を作ったセッションのプロジェクト（MVP20。未指定は null）は、
                # ファイルの行にだけ付ける（読み込み load_memories は従来の3項目だけを返す）
                append_memories(
                    self.memory_path, [{**self._with_utterance(m), "project": self.project} for m in accepted]
                )
            except MemoryStoreError as e:
                self._stage_failure = primary.OUTCOME_FAILED
                return [], warnings + [str(e)]
            self.memories.extend(accepted)
            self.memory_scopes.extend([own] * len(accepted))
        return accepted, warnings

    @_staged(primary.STAGE_WORKING_MEMORY)
    def update_working_memory(self, user_text):
        """ユーザー発話から作業記憶の候補を提案させ、検証して反映し、(変更のリスト, 警告メッセージ) を返す。

        抽出の入力は現在の作業記憶とユーザー発話だけで、assistantの発言は渡さない。
        LLMは候補（add / replace / remove）を提案するだけで、採用の判断と状態の書き換えはここで行う。
        現在状態を保存してから変更履歴を追記する。
        失敗しても例外にはせず、警告として返す（会話本体を止めないため）。
        """
        if not self.working_memory_path:
            return [], []
        if self.working_memory_write_blocked:
            self._stage_failure = primary.OUTCOME_SKIPPED
            return [], [f"作業記憶の更新を停止しています（{self.working_memory_write_blocked}）"]
        try:
            candidates = parse_working_memory_candidates(
                self.llm.extract_working_memory(user_text, self.working_memory)
            )
        except (LLMError, WorkingMemoryError) as e:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], [f"作業記憶を抽出できませんでした: {e}"]

        updated, changes, warnings = apply_candidates(self.working_memory, candidates, user_text)
        if changes:
            try:
                # プロジェクトを指定したセッションは、プロジェクトごとのファイルとして書く（MVP21）
                save_working_memory(self.working_memory_path, updated, project=self.project)
            except WorkingMemoryError as e:
                self._stage_failure = primary.OUTCOME_FAILED
                return [], warnings + [str(e)]
            self.working_memory = updated
            if self.working_memory_history_path:
                try:
                    append_working_memory_history(
                        self.working_memory_history_path,
                        [{**self._with_utterance(c), **({"project": self.project} if self.project is not None else {})}
                         for c in changes],
                    )
                except WorkingMemoryError as e:
                    # 現在状態は保存できているので、変更は有効なまま警告だけ返す
                    warnings.append(str(e))
        return changes, warnings

    # --- 判断の記憶（MVP16） ---

    def _decision_state(self):
        """判断の記憶を読み込んで状態を返す。読めなければ decision_problem を設定して None を返す。

        状態はファイルのイベントから毎回作り直す（このセッションの外で追記されても、古い状態で判断しない）。
        """
        try:
            log = decision_memory.read_log(self.decision_path)
            state = decision_memory.replay(log["events"])
        except DecisionError as e:
            self.decision_problem = str(e)
            return None
        self.decision_problem = None
        # 末尾の書き込み途中の記録は適用しない（完了した行だけの状態を使う）。残っている間は書き込まない
        self.decision_incomplete = (
            "判断の記憶の末尾に、書き込みが完了していない記録があります（再起動すると退避して取り除きます）"
            if log["incomplete_tail"] is not None
            else None
        )
        state["event_count"] = log["transactions"]
        return state

    def _has_decisions(self):
        if not self.decision_path or "decisions" in self.withheld:
            return False
        state = self._decision_state()
        return state is None or bool(decision_memory.project_decisions(state, self.project))

    def decision_context(self, queries=(), others=()):
        """回答AI・抽出AIへ渡す、現在のプロジェクトの判断（decisions.select_for_prompt）。

        others は、ほかの記憶領域の項目（作業記憶・このターンで取得した従来形式の記憶）。終了・変更された判断と
        同じ発言から作られた項目を stale_records として示す。読み込めなければ {"status": "unavailable"}（判断が無いとは扱わない）。
        """
        if "decisions" in self.withheld:
            # 完全性を確かめられない判断のログから作った状態は、渡さない（判断が無いとも、読めないとも区別する）
            return {"status": "withheld", "project": self.project, "state": self.withheld["decisions"]}
        state = self._decision_state()
        if state is None:
            return {"status": "unavailable", "project": self.project}
        return {"status": "available", **decision_memory.select_for_prompt(state, self.project, queries, others)}

    def _other_records(self, memories=()):
        """判断と照らし合わせる、ほかの記憶領域の項目（作業記憶の全項目と、取得した従来形式の記憶）。"""
        records = [
            {"source": "working memory", "field": field, "text": item.get("text"), "evidence": item.get("evidence")}
            for field, items in (self.usable_working_memory() or {}).items()
            for item in items
        ]
        records += [{"source": "retrieved memories", "text": m.get("text"), "evidence": m.get("evidence")} for m in memories]
        return records

    def _decision_write_problem(self):
        if not self.decision_path:
            return "判断の記憶の保存先が設定されていません"
        if self.decision_write_blocked:
            return f"判断の記憶の書き込みを停止しています（{self.decision_write_blocked}）。再起動してください"
        if self.decision_incomplete:
            return self.decision_incomplete
        return None

    def _append_decisions(self, events):
        """判断の記憶へイベントをまとめて追記する。途中まで書いた行を取り除けなければ、以後は書き込まない。

        一次記憶のイベントを書いた後、判断の記憶へ写し終える前に抜けた（Ctrl+C の KeyboardInterrupt など、例外の種類を問わない）
        ときは、写しへの書き込みの失敗と同じに扱い、このセッションでは判断の記憶へ書かない（続きを書くと、写しの途中に欠けが
        できるため。一次記憶には記録済みなので、次の起動時に、末尾に続く記録として補う）。
        """
        before = self._event_seq()
        try:
            self._append_decisions_mirrored(events)
        except BaseException:
            if self._event_written_since(before) and not self.decision_write_blocked:
                self.decision_write_blocked = mirror_interrupted("判断の記憶")
            raise

    def _append_decisions_mirrored(self, events):
        recorded = None
        if self.event_log is not None:
            # MVP22: 一次記憶のイベントを先に書く（1つの発言・操作のイベントを、1件のイベントにまとめる）。
            # 承認（確認・取り消し・却下の y）による変更か、AI の候補を Python が確かめただけの登録かを区別して残す
            approved = any(
                e.get("mode") == decision_memory.MODE_CONFIRMED
                or e["event"] in (decision_memory.EVENT_REVERT, decision_memory.EVENT_REJECT)
                for e in events
            )
            refs = []
            if self.current_event_id:
                refs = [{"rel": "approved_by" if approved else "derived_from", "event_id": self.current_event_id}]
            try:
                recorded = self.event_log.append(
                    primary.KIND_DECISION, primary.CLASS_TRANSITION, {"events": list(events)}, refs=refs,
                    actor={"role": "user" if approved else "system", "id": self.member_id if approved else None},
                    ext={"basis": primary.BASIS_HUMAN_APPROVED if approved else primary.BASIS_AUTO_VALIDATED},
                )
            except primary.EventError as e:
                raise DecisionError(f"判断の記録を一次記憶へ保存できませんでした: {e}") from e
        try:
            decision_memory.append_events(self.decision_path, events, extra=self._mirror(recorded) or None)
        except PartialWriteError as e:
            self.decision_write_blocked = str(e)
            raise DecisionError(f"判断の記憶を保存できませんでした: {e}") from e
        except DecisionError as e:
            if recorded is not None:
                self.decision_write_blocked = f"判断の記憶へ記録を写せませんでした（一次記憶には記録済みで、次の起動時に補います）: {e}"
            raise

    @_staged(primary.STAGE_DECISIONS)
    def update_decisions(self, user_text):
        """ユーザー発話から判断の候補を提案させ、検証して記録し、(追記したイベント, 警告メッセージ) を返す。

        抽出AIへ渡すのは、現在のプロジェクトの判断（有効・確認待ち・最近終わったもの、上限つき）、
        直前のユーザー発言（MAX_RECENT_UTTERANCES 件まで、1つあたり MAX_UTTERANCE_CHARS 文字まで。AIの応答は渡さない）、
        現在の発言だけ。根拠は現在の発言にある部分だけを認める（直前の発言は指示語の特定にだけ使う）。
        失敗しても例外にはせず、警告として返す（会話本体を止めないため）。
        """
        if not self.decision_path:
            return [], []
        problem = self._decision_write_problem()
        if problem:
            self._stage_failure = primary.OUTCOME_SKIPPED
            return [], [problem]
        state = self._decision_state()
        if state is None:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], [f"判断の記憶を読み込めないため、判断を記録しませんでした: {self.decision_problem}"]
        context = {"status": "available", **decision_memory.select_for_prompt(state, self.project)}
        recent = [decision_memory._truncate(t) for t in decision_memory.recent_user_texts(self.messages)]
        try:
            raw = self.llm.extract_decisions(user_text, context, recent)
            candidates, recovered = decision_memory.parse_candidates(raw)
        except (LLMError, DecisionError) as e:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], [f"判断を抽出できませんでした: {e}"]
        warnings = ["判断の抽出結果にJSON以外の前置きがあったため、末尾のJSONだけを解析しました"] if recovered else []
        # 直前の発言は、省略前の全文で照合する（省略した部分を根拠にした引用も、発言にあれば認める）
        full_recent = decision_memory.recent_user_texts(self.messages)
        events, rejected = decision_memory.plan_extraction(
            state,
            self.project,
            candidates,
            user_text,
            full_recent,
            self.turn_started_at or timestamp_now(),
            timestamp_now(),
            utterance_id=self.current_utterance_id,
        )
        warnings += rejected
        if not events:
            return [], warnings
        fresh = self._decision_state()
        if fresh is None or fresh["event_count"] != state["event_count"]:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], warnings + ["判断の記憶がこのターンの間に変更されたため、今回の判断は記録しませんでした"]
        if self.event_log is not None:
            # MVP22: 統合しても変わらない ID（gid）と、対象の判断の版を足す（項目の追加だけ。d001 などはそのまま使う）
            decision_memory.annotate_shared_ids(events, state, self.current_event_id)
        try:
            self._append_decisions(events)
        except DecisionError as e:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], warnings + [str(e)]
        return events, warnings

    def decision_overview(self):
        """現在のプロジェクトの判断の一覧（登録順）。読めなければ DecisionError。"""
        state = self._decision_state()
        if state is None:
            raise DecisionError(f"判断の記憶を読み込めません: {self.decision_problem}")
        return decision_memory.project_decisions(state, self.project), state

    def decision_proposals_overview(self):
        """現在のプロジェクトの確認待ちと、確定できない理由（できれば None）。"""
        if not self.decision_path:
            return []
        state = self._decision_state()
        if state is None:
            raise DecisionError(f"判断の記憶を読み込めません: {self.decision_problem}")
        return [(p, decision_memory.proposal_problem(state, p)) for p in decision_memory.open_proposals(state, self.project)]

    def decision_revert_overview(self):
        """現在のプロジェクトの、取り消していない判断の登録・変更（新しい順）と、取り消せない理由。"""
        if not self.decision_path:
            return []
        state = self._decision_state()
        if state is None:
            raise DecisionError(f"判断の記憶を読み込めません: {self.decision_problem}")
        changes = [
            c for c in state["changes"].values() if c.get("project") == self.project and not c["reverted_by"]
        ]
        return [
            (c, decision_memory.change_revert_problem(state, c["change_id"]), decision_memory.describe_revert(state, c["change_id"]))
            for c in reversed(changes)
        ]

    def start_decision_confirmation(self, proposal_id):
        """確認待ち（dp…）の確定を始める。表示する文面を返し、出力が終わったら mark_decision_presented を呼ぶ。

        AI は呼ばない。表示した内容をそのまま実行するかを y/N で尋ねる（値の置き換えではなく、判断の終了・置き換え・訂正）。
        """
        return self._prepare_decision("confirm", proposal_id)

    def _new_code(self):
        """承認を求める文面の確認コード。端末から使う起動でなければ None（y で答える）。"""
        return self.codes.new() if self.codes else None

    def start_decision_revert(self, change_id):
        """判断の登録・変更（dc…）の取り消しを始める。表示する文面を返す。"""
        return self._prepare_decision("revert", change_id)

    def _prepare_decision(self, kind, target_id):
        self.prepared_decision = None
        problem = self._decision_write_problem()
        if problem:
            raise DecisionError(problem)
        state = self._decision_state()
        if state is None:
            raise DecisionError(f"判断の記憶を読み込めません: {self.decision_problem}")
        if kind == "confirm":
            proposal = state["proposals"].get(target_id)
            if proposal is None or proposal.get("project") != self.project:
                raise DecisionError(f"このプロジェクトに {target_id} という確認待ちの判断はありません")
            problem = decision_memory.proposal_problem(state, proposal)
            if problem:
                raise DecisionError(f"{target_id} は確認できません: {problem}")
            lines = decision_memory.describe_proposal(state, proposal)
            prompt = "実行しますか？（y/N）"
        elif kind == "reject":
            if self.event_log is None:
                raise DecisionError("却下の記録には、一次記憶のイベントの保存先が必要です（このセッションでは使えません）")
            proposal = state["proposals"].get(target_id)
            if proposal is None or proposal.get("project") != self.project:
                raise DecisionError(f"このプロジェクトに {target_id} という確認待ちの判断はありません")
            if proposal["status"] != decision_memory.PROPOSAL_OPEN:
                raise DecisionError(f"{target_id} は既に確定・却下されています")
            lines = decision_memory.describe_rejection(state, proposal)
            try:
                first = primary.FEATURE_DECISION_REJECT not in primary.load_store(self.events_dir)["features"]
            except primary.EventError as e:
                raise DecisionError(str(e)) from e
            if first:
                lines.append(REJECT_COMPAT_NOTICE)
            prompt = "却下しますか？（y/N）"
        else:
            change = state["changes"].get(target_id)
            if change is None or change.get("project") != self.project:
                raise DecisionError(f"このプロジェクトに {target_id} という判断の登録・変更はありません")
            problem = decision_memory.change_revert_problem(state, target_id)
            if problem:
                raise DecisionError(f"{target_id} は取り消せません: {problem}")
            lines = [decision_memory.describe_revert(state, target_id)]
            prompt = "取り消しますか？（y/N）"
        code = self._new_code()
        prompt = with_code(prompt, code)
        self.prepared_decision = {
            "kind": kind,
            "target_id": target_id,
            "presented": "\n".join([*lines, prompt]),
            "event_count": state["event_count"],
            "code": code,
        }
        return {"lines": lines, "prompt": prompt}

    def start_review(self, request):
        """会話の候補の承認・「承認しない」・その取り消し・当初の目的の登録（approval.Request）を始める。表示する文面を返す。

        AI は呼ばない。ここでは何も書かない。始められなければ DecisionError。
        """
        self.prepared_decision = None
        if self.desk is None:
            raise DecisionError("会話の候補の確認は、確認専用の起動（ai-context-memory review）で行ってください")
        problem = self._decision_write_problem()
        if problem:
            raise DecisionError(problem)
        prepared, code = self.desk.prepare(request), self._new_code()
        prepared = prepared.with_code(code)
        self.prepared_decision = {"kind": prepared.kind, "target_id": prepared.name, "presented": prepared.presented,
                                  "event_count": prepared.transactions, "request": request, "prepared": prepared, "code": code}
        return {"lines": prepared.lines, "prompt": prepared.prompt}

    def _approve_review(self, waiting, user_text):
        """候補の承認などの、承認の入力を受け取った後の実行。保存先から読み直して、見せたときと同じ内容のときだけ書く。"""
        kind, target_id, given = waiting["kind"], waiting["target_id"], user_text.strip()

        def stopped(status, reason):
            return DecisionResult(status, kind, target_id, reason=reason)

        problem = self._decision_write_problem()
        if problem:
            return stopped(CONFIRMATION_FAILED, problem)
        state = self._decision_state()
        if state is None:
            return stopped(CONFIRMATION_FAILED, f"判断の記憶を読み込めません: {self.decision_problem}")
        try:
            again = self.desk.prepare(waiting["request"]).with_code(waiting["code"])
        except DecisionError as e:
            return stopped(CONFIRMATION_REJECTED, f"表示した後に、候補か判断の記憶が変わっています: {e}")
        if again != waiting["prepared"] or state["event_count"] != waiting["event_count"]:
            return stopped(CONFIRMATION_REJECTED, "表示した後に、候補か判断の記憶が変わっています。もう一度、内容を確かめてください")
        if not again.drafts:  # 「承認しない」と、その取り消し。候補の保存先に記録し、判断の記憶には書かない
            try:
                record = self.desk.record(again, given)
            except DecisionError as e:
                return stopped(CONFIRMATION_FAILED, str(e))
            return DecisionResult(CONFIRMATION_APPLIED, kind, target_id, event=record)
        events = again.events(given, timestamp_now())
        try:
            if self.event_log is not None:
                decision_memory.annotate_shared_ids(events, state, self.current_event_id)
            # 追記する前に、適用できることを確かめる
            decision_memory.replay([*decision_memory.load_events(self.decision_path), *events])
        except DecisionError as e:
            return stopped(CONFIRMATION_REJECTED, str(e))
        try:
            self._append_decisions(events)
        except DecisionError as e:  # 一次記憶には記録できていれば、そのことも伝える（次の起動時に、登録が補われる）
            return stopped(CONFIRMATION_FAILED, self.decision_write_blocked or str(e))
        return DecisionResult(CONFIRMATION_APPLIED, kind, target_id, event=events[0], events=events)

    def start_decision_rejection(self, proposal_id):
        """確認待ち（dp…）の却下を始める（MVP22）。表示する文面を返す。AI は呼ばない。利用者の承認の入力だけで実行する。"""
        return self._prepare_decision("reject", proposal_id)

    def start_pending_dismissal(self, pending_id):
        """長期状態の保留（p…）の却下を始める（MVP22）。表示する文面を返す。始められなければ ConfirmationError。

        却下は、保留を閉じるだけで、現在の値は変えない（確認できない予定の保留・対象の無い保留も閉じられる）。
        """
        self.prepared_decision = None
        if self.event_log is None:
            raise ConfirmationError("却下の記録には、一次記憶のイベントの保存先が必要です（このセッションでは使えません）")
        if not self.memory_pending_path:
            raise ConfirmationError("長期保留の保存先が設定されていないため、却下できません")
        if self.write_blocked:
            raise ConfirmationError(f"長期状態の書き込みを停止しているため、却下できません（{self.write_blocked}）")
        if self.active_confirmation or self.awaiting_approval or self.awaiting_revert:
            raise ConfirmationError("ほかの確認・取り消しの途中のため、却下できません")
        if not PENDING_ID_PATTERN.fullmatch(pending_id or ""):
            raise ConfirmationError(f"保留の ID の形式が不正です: {pending_id}（例: /reject p001）")
        pending = self._own_pending(pending_id)
        if pending["status"] != PENDING_STATUS_UNRESOLVED:
            raise ConfirmationError(f"{pending_id} は未解決の保留ではありません（{pending['status']}）")
        key = pending["target_key"] or pending["proposed_key"]
        lines = [
            f"発言: {pending['evidence']}",
            f"実行する内容: 保留 {pending_id}（{pending['subject']}.{key}: {pending['proposed_value'] or '値不明'}）を却下します。"
            "現在の値は変えません（保留と発言の記録は残ります。却下は取り消せません。必要なら、あらためて述べてください）",
        ]
        try:
            first = primary.FEATURE_PENDING_DISMISSED not in primary.load_store(self.events_dir)["features"]
        except primary.EventError as e:
            raise ConfirmationError(str(e)) from e
        if first:
            lines.append(DISMISS_COMPAT_NOTICE)
        code = self._new_code()
        prompt = with_code("却下しますか？（y/N）", code)
        self.prepared_decision = {"kind": "dismiss", "target_id": pending_id, "presented": "\n".join([*lines, prompt]),
                                  "event_count": None, "pending": dict(pending), "code": code}
        return {"lines": lines, "prompt": prompt}

    def _apply_dismissal(self, pending_id, dismissed_at, event):
        """保留を却下済みにして保存する。同じ却下が反映済みなら何もしない。未解決でなければ StructuredMemoryError。"""
        event_id = event["event_id"]
        pending = self._pending(pending_id)
        if pending is None:
            raise StructuredMemoryError(f"保留 {pending_id} がありません")
        if pending["status"] == PENDING_STATUS_DISMISSED and pending.get("dismissal_event_id") == event_id:
            return
        if pending["status"] != PENDING_STATUS_UNRESOLVED:
            raise StructuredMemoryError(f"保留 {pending_id} は未解決ではありません（{pending['status']}）")
        dismissed = {**pending, "status": PENDING_STATUS_DISMISSED, "dismissed_at": dismissed_at,
                     "dismissal_event_id": event_id, "dismissal_event_session": event["session_id"]}
        updated = [dismissed if p is pending else p for p in self.memory_pending]
        save_memory_pending(self.memory_pending_path, updated)
        self.memory_pending = updated

    def _approve_dismissal(self, waiting, user_text):
        """保留の却下の、承認の入力を受け取った後の実行。却下の記録（表示した文面・入力・保留の内容）を一次記憶へ先に書く。"""
        target_id = waiting["target_id"]

        def failed(status, reason):
            return DecisionResult(status, "dismiss", target_id, reason=reason)

        if self.write_blocked:
            return failed(CONFIRMATION_FAILED, f"長期状態の書き込みを停止しています（{self.write_blocked}）")
        pending = self._pending(target_id)
        if pending is None or dict(pending) != waiting["pending"]:
            return failed(CONFIRMATION_REJECTED, "表示した後に保留が変更されています")
        try:
            if load_memory_pending(self.memory_pending_path) != self.memory_pending:
                return failed(CONFIRMATION_REJECTED, "長期保留ファイルが、このセッションの外で変更されています")
        except StructuredMemoryError as e:
            return failed(CONFIRMATION_FAILED, f"ファイルを確かめられません: {e}")
        now = timestamp_now()
        before = self._event_seq()
        try:
            try:
                # 旧版のコードで読めなくなる機能を使うことを、使う前に記憶ストアへ記録する
                primary.add_feature(self.events_dir, primary.FEATURE_PENDING_DISMISSED)
                event = self.event_log.append(
                    primary.KIND_PENDING_DISMISS, primary.CLASS_TRANSITION,
                    {"pending_id": target_id, "dismissed_at": now, "presented": waiting["presented"],
                     "approval_input": user_text.strip(), "pending": waiting["pending"]},
                    actor={"role": "user", "id": self.member_id},
                    refs=[{"rel": "approved_by", "event_id": self.current_event_id}] if self.current_event_id else [],
                    ext={"basis": primary.BASIS_HUMAN_APPROVED},
                )
            except primary.EventError as e:
                return failed(CONFIRMATION_FAILED, f"却下を一次記憶へ記録できませんでした: {e}")
            try:
                self._apply_dismissal(target_id, now, event)
            except StructuredMemoryError as e:
                self.write_blocked = f"却下は一次記憶に記録済みですが、長期保留へ反映できませんでした（次の起動時に補います）: {e}"
                return failed(CONFIRMATION_FAILED, self.write_blocked)
        except BaseException:
            # イベントを書いた後、長期保留へ反映し終える前に抜けた：反映の失敗と同じに扱う（_append_decisions と同じ）
            if self._event_written_since(before) and not self.write_blocked:
                self.write_blocked = mirror_interrupted("長期保留")
            raise
        return DecisionResult(CONFIRMATION_APPLIED, "dismiss", target_id, event=event)

    def abandon_prepared_decision(self):
        self.prepared_decision = None

    def mark_decision_presented(self):
        """表示が終わった確認・取り消しを、y/N の待ち状態にする。会話原文へ表示した文面を残す。"""
        prepared, self.prepared_decision = self.prepared_decision, None
        if prepared is None:
            raise DecisionError("表示した確認がありません")
        error = self._append_conversation(
            {"role": "assistant", "content": prepared["presented"], "decision_operation": prepared["kind"], "decision_ref": prepared["target_id"]}
        )
        if error:
            raise DecisionError(f"確認の文面を会話原文へ保存できませんでした: {error}")
        self.awaiting_decision = prepared

    def cancel_decision(self, reason):
        """y/N を待っている判断の確認・取り消しをやめる。何も変えない。"""
        waiting, self.awaiting_decision = self.awaiting_decision, None
        self.prepared_decision = None
        if waiting:
            return [f"{DECISION_KIND_LABELS[waiting['kind']]} {waiting['target_id']} を中止しました（{reason}）。何も変更していません"]
        return []

    def approve_decision(self, user_text):
        """y/N（端末では確認コード）の入力を受け取り、承認なら確認待ちを確定する、または登録・変更を取り消す。DecisionResult を返す。

        どの入力でも、答え待ちは1回で終わる（確認コードは、合っても違っても、もう使えない）。表示した後に判断の記憶が変わっていたら実行しない。
        入力は会話原文に残し、保存できなければ実行しない。
        """
        waiting, self.awaiting_decision = self.awaiting_decision, None
        kind, target_id = waiting["kind"], waiting["target_id"]
        error = self._append_conversation(
            {"role": "user", "content": user_text, "decision_operation": kind, "decision_ref": target_id}
        )
        if error:
            return DecisionResult(CONFIRMATION_FAILED, kind, target_id, reason=f"入力を会話原文へ保存できませんでした: {error}")
        if not approves(user_text, waiting["code"]):
            return DecisionResult(CONFIRMATION_DECLINED, kind, target_id, warnings=retry_notes(user_text, waiting["code"]))
        if kind == "dismiss":
            return self._approve_dismissal(waiting, user_text)
        if kind in REVIEW_KINDS:
            return self._approve_review(waiting, user_text)
        problem = self._decision_write_problem()
        if problem:
            return DecisionResult(CONFIRMATION_FAILED, kind, target_id, reason=problem)
        state = self._decision_state()
        if state is None:
            return DecisionResult(CONFIRMATION_FAILED, kind, target_id, reason=f"判断の記憶を読み込めません: {self.decision_problem}")
        if state["event_count"] != waiting["event_count"]:
            return DecisionResult(CONFIRMATION_REJECTED, kind, target_id, reason="表示した後に判断の記憶が変更されています")
        now = timestamp_now()
        try:
            if kind == "confirm":
                event = decision_memory.plan_confirmation(state, target_id, user_text.strip(), waiting["presented"], now)
            elif kind == "reject":
                event = decision_memory.plan_rejection(state, target_id, user_text.strip(), waiting["presented"], now)
            else:
                problem = decision_memory.change_revert_problem(state, target_id)
                if problem:
                    raise DecisionError(problem)
                revert_id = decision_memory._next_id("dr", list(state["reverts"]))
                event = decision_memory.plan_revert(state, target_id, revert_id, now)
                event["presented"] = waiting["presented"]
                event["approval_input"] = user_text.strip()
            if self.event_log is not None:
                decision_memory.annotate_shared_ids([event], state, None)  # 対象の判断の版を残す
            # 追記する前に、適用できることを確かめる
            decision_memory.replay([*decision_memory.load_events(self.decision_path), event])
        except DecisionError as e:
            return DecisionResult(CONFIRMATION_REJECTED, kind, target_id, reason=str(e))
        if kind == "reject":
            try:
                # 旧版のコードで読めなくなる機能を使うことを、使う前に記憶ストアへ記録する
                primary.add_feature(self.events_dir, primary.FEATURE_DECISION_REJECT)
            except primary.EventError as e:
                return DecisionResult(CONFIRMATION_FAILED, kind, target_id, reason=str(e))
        try:
            self._append_decisions([event])
        except DecisionError as e:
            return DecisionResult(CONFIRMATION_FAILED, kind, target_id, reason=str(e))
        return DecisionResult(CONFIRMATION_APPLIED, kind, target_id, event=event)

    def _store_problem(self):
        """保存されている現在値が、このセッションの持っている現在値と同じかを確かめる。同じなら None、違えば理由。

        抽出AIへ渡す key の一覧が「保存されている属性のすべて」だと言えるのは、同じだと確かめられたときだけ。
        """
        try:
            stored = load_memory_state(self.memory_state_path)
        except StructuredMemoryError:
            return "保存されている長期状態を読み込めませんでした"
        if stored != self.memory_state:
            return "保存されている長期状態が、このセッションの外で変更されています"
        return None

    def _cross_project_hold(self):
        """長期状態の現在値を、このセッションの発言で自動で置き換えてよいかを確かめる関数を返す（MVP20。暫定の安全策）。

        長期状態にはプロジェクトの欄が無い。現在値を登録したセッションのプロジェクトは、その値を作った変更履歴のイベントの
        発言 ID（MVP19）から、会話原文のその発言に記録されたプロジェクトでたどる。返す関数は、現在値の項目を受け取り、
        置き換えてよければ None、保留にするなら理由を返す:
        - 登録したセッションのプロジェクトが、このセッションと同じ（未指定どうしを含む）：置き換えてよい
        - 違う：保留（別のプロジェクトのセッションで登録した値を、確認なしに置き換えない）
        - たどれない（MVP18 までの値・変更履歴や会話原文を読めないなど）：プロジェクトを指定したセッションでは保留。
          未指定のセッションでは置き換えてよい（プロジェクトを使わない既存の利用者の動作を変えないため。
          MVP18 までにプロジェクトを指定して登録した値は、未指定のセッションから置き換えられる：残る限界）
        保留は /confirm で利用者が確認すれば確定できる。値を推測で分類はしない。
        """
        cache = {}

        def sources_of():
            if "data" not in cache:
                events, index = None, None
                try:
                    events = self._history()
                except StructuredMemoryError:
                    pass
                if self.history_path:
                    log = sources.read_conversation(self.history_path)
                    if log.readable:
                        index = log.by_id()
                cache["data"] = (events, index)
            return cache["data"]

        def origin(item):
            """現在値を登録したセッションの範囲（memory.own_scope の形）。たどれなければ None。"""
            events, index = sources_of()
            if events is None or index is None:
                return None
            made = [
                e for e in events
                if e.get("subject") == item["subject"] and e.get("key") == item["key"] and e.get("value") == item["value"]
                and e.get("operation") in (OP_ADD, OP_REPLACE)
            ]
            if not made or not made[-1].get("utterance_id"):
                return None
            found = index.get(made[-1]["utterance_id"]) or []
            if len(found) != 1 or not found[0].project_known:
                return None
            return own_scope(found[0].project)

        def hold(item):
            registered = origin(item)
            if registered == own_scope(self.project):
                return None
            if registered is None:
                if self.project is None:
                    return None
                return (
                    "この値を登録したセッションのプロジェクトを確かめられないため、"
                    f"プロジェクト「{self.project}」のセッションからは自動では置き換えません"
                )
            where = f"プロジェクト「{registered[1]}」" if registered[1] is not None else "プロジェクト未指定"
            here = f"プロジェクト「{self.project}」" if self.project is not None else "プロジェクト未指定"
            return f"この値は{where}のセッションで登録されたため、{here}のセッションからは自動では置き換えません"

        return hold

    @_staged(primary.STAGE_MEMORY_STATE)
    def update_memory_state(self, user_text, retrieval=None):
        """ユーザー発話と既存の値の関係をLLMに判断させ、検証して反映し、(変更のリスト, 警告メッセージ) を返す。

        判断の入力は現在値とユーザー発話だけで、assistantの発言は渡さない。
        LLMは関係（replace / coexist / pending / no_change）を判断するだけで、
        実行してよいかの確認と状態の書き換えはここで行う。確認できない置き換えは保留にする。
        変更は、現在値の変更（operation が add / replace）と、新しく保存した保留（operation が pending）。
        現在値を保存してから変更履歴を追記し、保留は別のファイルへ保存する。
        失敗しても例外にはせず、警告として返す（会話本体を止めないため）。

        MVP15: LLMへ見せる現在値の範囲は extraction_view で決める（属性が少なければ従来どおり全量、
        多ければ key の一覧と一部の値）。retrieval（このターンの retrieve の結果）があれば、検索プランナーが選んだ属性と
        検索語に一致した属性の値を渡す。検証は、見せた範囲によらず現在値の全量に対して行う。
        LLMへ渡した key の一覧が保存されている属性のすべてだと確かめられないとき（属性が多すぎて一覧を渡さなかった、
        保存されている現在値を読めない・セッションの外で変わった）は、新しい key を自動では追加せず保留にする。
        保存されている現在値を読めない・セッションの外で変わったときは、置き換えも自動では行わず保留にする
        （このセッションの現在値で、保存されている内容を上書きしないため。/confirm と /revert もこの状態では実行しない）。
        """
        if not self.memory_state_path:
            return [], []
        if self.write_blocked:
            self._stage_failure = primary.OUTCOME_SKIPPED
            return [], [f"長期状態の書き込みを停止しています（{self.write_blocked}）。再起動してください"]
        view = extraction_view(
            self.memory_state,
            user_text,
            store_problem=self._store_problem(),
            selected=retrieval.selected_attributes if retrieval else (),
            queried=retrieval.query_attributes if retrieval else (),
            pending=self.visible_pending(),
        )
        self.last_extraction_view = view
        try:
            # mode が full なら view["items"] は現在値の全量で、LLMへの入力は従来と同じ
            raw = self.llm.extract_structured_memory(user_text, view["items"], view)
            candidates, recovered = parse_extraction(raw)
        except (LLMError, StructuredMemoryError) as e:
            self._stage_failure = primary.OUTCOME_FAILED
            return [], [f"長期状態を抽出できませんでした: {e}"]

        warnings = []
        if recovered:
            warnings.append("長期状態の抽出結果にJSON以外の前置きがあったため、末尾のJSONだけを解析しました")
        timestamp = timestamp_now()
        updated, results, rejected = apply_structured_candidates(
            self.memory_state,
            candidates,
            user_text,
            timestamp,
            new_key_hold=view["coverage_reason"] if view["key_coverage"] != COVERAGE_COMPLETE else None,
            write_hold=view["coverage_reason"] if view["key_coverage"] == COVERAGE_UNAVAILABLE else None,
            replace_hold=self._cross_project_hold(),
        )
        warnings += rejected
        changes = [c for c in results if c["operation"] in (OP_ADD, OP_REPLACE)]
        # 根拠にした発言の ID は、変更履歴のイベントと保留に記録する（現在値のファイルの形式は変えない。MVP19）
        held = [self._with_utterance(c) for c in results if c["operation"] == OP_PENDING]
        if changes:
            try:
                save_memory_state(self.memory_state_path, updated)
            except StructuredMemoryError as e:
                changes = []
                warnings.append(str(e))
                self._stage_failure = primary.OUTCOME_FAILED
            else:
                self.memory_state = updated
                if self.memory_history_path:
                    try:
                        append_memory_history(
                            self.memory_history_path, [self._with_utterance(c) for c in changes], timestamp
                        )
                    except StructuredMemoryError as e:
                        # 現在値は保存できているので、変更は有効なまま警告だけ返す
                        warnings.append(str(e))
                        if isinstance(e, PartialWriteError):
                            # 変更履歴の末尾が壊れている可能性があるので、以後は長期状態を書き換えない
                            self.write_blocked = str(e)
        added = []
        if held and self.memory_pending_path:
            pending, added = add_pending(self.memory_pending, held, timestamp)
            if added:
                try:
                    save_memory_pending(self.memory_pending_path, pending)
                except StructuredMemoryError as e:
                    added = []
                    warnings.append(str(e))
                else:
                    self.memory_pending = pending
        return changes + [{"operation": OP_PENDING, **item} for item in added], warnings
