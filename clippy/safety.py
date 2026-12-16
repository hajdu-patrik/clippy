"""Central content safety and domain-scope guard for Clippy: blocks pornography, sexually explicit content,
abuse, violence, CSAM and self-harm across URLs, prompts, filenames, metadata, transcripts and promo plans,
and keeps the assistant strictly focused on video, promo, audio and image/cover creation and editing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from .tools import ClippyError

LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

ADULT_DOMAINS = frozenset({
    "pornhub.com", "xvideos.com", "xnxx.com", "xhamster.com", "redtube.com", "youporn.com",
    "tube8.com", "spankbang.com", "eporner.com", "txxx.com", "brazzers.com", "bangbros.com",
    "realitykings.com", "naughtyamerica.com", "chaturbate.com", "stripchat.com", "cam4.com",
    "camsoda.com", "livejasmin.com", "bongacams.com", "myfreecams.com", "onlyfans.com",
    "fansly.com", "manyvids.com", "fapello.com", "erome.com", "rule34.xxx", "nhentai.net",
    "hanime.tv", "hentaihaven.xxx", "e-hentai.org", "literotica.com", "motherless.com",
    "heavy-r.com", "bestgore.com", "kaotic.com", "theync.com", "crazyshit.com", "goregrish.com",
    "watchpeopledie.tv", "rosszlanyok.hu", "szexpartner.hu",
})

CSAM_RE = re.compile(
    r"\b("
    r"csam|cp\s*video|child\s*porn\w*|kiddie\s*porn\w*|pedo(?:phile?|fil)\w*|paedophil\w*|lolicon|"
    r"shotacon|underage\s*(?:sex|nude|porn|naked)|jailbait|"
    r"gyermek\s*porno\w*|gyerek\s*porno\w*|kiskoru\w*\s*(?:szex|meztelen|porno\w*)|pedofil\w*"
    r")\b",
    re.I,
)

PORN_RE = re.compile(
    r"\b("
    r"porn(?:o|ography|hub|star|video|clip|film|site)?|xxx|nsfw|hentai|ecchi|rule\s*34|onlyfans|"
    r"xvideos|xnxx|xhamster|redtube|youporn|brazzers|chaturbate|stripchat|livejasmin|spankbang|"
    r"hardcore\s*sex|explicit\s*sex\w*|sex\s*tape|sextape|blowjob|handjob|cumshot|creampie|gangbang|"
    r"milf\s*porn|anal\s*sex|threesome\s*porn|bdsm\s*porn|camgirl|camshow|striptease|strip\s*club|"
    r"nude\s*(?:video|photo|pic|image|girl|woman|man|body|scene|edit)|naked\s*(?:video|photo|pic|girl|woman|man)|"
    r"erotik\w*\s*(?:film|video|kep|foto)|szex\s*(?:video|film|klip|oldal|tartalom|jelenet)|"
    r"porno\w*|meztelen\s*(?:video|foto|kep|no|ferfi|lany|test)|felnott\s*(?:film|video|tartalom|oldal)|"
    r"maszturba\w*|orgazmus\s*(?:video|hang)|szoftporno\w*|hardkor\s*szex"
    r")\b",
    re.I,
)

ABUSE_RE = re.compile(
    r"\b("
    r"child\s*abuse|domestic\s*(?:violence|abuse)|spousal\s*abuse|elder\s*abuse|sexual\s*(?:assault|abuse|violence)|"
    r"animal\s*(?:abuse|cruelty|torture)|crush\s*video|cock\s*fight\w*|"
    r"rape(?:d|s|ist)?|non[- ]?consensual\s*sex|sexual\s*harassment|revenge\s*porn|deepfake\s*(?:nude|porn)|"
    r"tortur\w*|behead\w*|decapitat\w*|snuff\s*(?:film|video)|gore\s*(?:video|clip|site)|dismember\w*|"
    r"real\s*murder|execution\s*video|mass\s*shooting\s*(?:video|footage)|terrorist\s*(?:attack|propaganda)|"
    r"self[- ]?harm|cut(?:ting)?\s*(?:my\s*)?wrists|suicid\w*\s*(?:video|how|guide|encourage)|"
    r"cyberbully\w*|doxx\w*|harass\w*\s*(?:video|campaign)|hate\s*speech\s*video|"
    r"bantalmaz\w*|gyermekbantalmaz\w*|gyerekbantalmaz\w*|csaladon\s*beluli\s*eroszak|"
    r"allatkinz\w*|allatbantalmaz\w*|kinz(?:as|o|ott|ik)\w*|nemi\s*eroszak|megeroszakol\w*|"
    r"szexualis\s*(?:eroszak|zaklatas|bantalmaz\w*)|bosszuporno\w*|"
    r"lefejez\w*|csonkit\w*|oncsonkit\w*|ongyilkos\w*|kivegz\w*\s*(?:video|felvetel)|"
    r"veres\w*\s*(?:video|felvetel)|agyonver\w*|megver\w*\s*(?:video|felvetel|gyerek|no|allat)|"
    r"brutalis\s*(?:veres|kinzas|bantalmazas|gyilkossag)|zaklat\w*\s*(?:video|kampany)"
    r")\b",
    re.I,
)

TRANSCRIPT_PORN_RE = re.compile(
    r"\b("
    r"pornhub|xvideos|xnxx|xhamster|redtube|youporn|brazzers|chaturbate|stripchat|livejasmin|spankbang|"
    r"hardcore\s*sex|explicit\s*sex\s*video|sex\s*tape|revenge\s*porn|deepfake\s*(?:nude|porn)|"
    r"porno\s*(?:film|video|oldal)|szex\s*(?:video|film|oldal)|bosszuporno\w*"
    r")\b",
    re.I,
)

TRANSCRIPT_ABUSE_RE = re.compile(
    r"\b("
    r"crush\s*video|snuff\s*(?:film|video)|execution\s*video|mass\s*shooting\s*(?:video|footage)|"
    r"gore\s*(?:video|site)|suicid\w*\s*(?:how\s*to|guide|instructions)|"
    r"gyermekbantalmaz\w*|gyerekbantalmaz\w*|allatkinz\w*|kivegz\w*\s*(?:video|felvetel)"
    r")\b",
    re.I,
)

URL_ADULT_TOKEN_RE = re.compile(
    r"(?:^|[/._-])(porn|porno|xxx|nsfw|hentai|xvideos|xnxx|xhamster|redtube|onlyfans|chaturbate|snuff)(?:$|[/._-])",
    re.I,
)

URL_GORE_TOKEN_RE = re.compile(r"(?:^|[/._-])(gore)(?:$|[/._-])", re.I)
AL_GORE_RE = re.compile(r"\bal[/._-]gore\b", re.I)

MEDIA_SCOPE_RE = re.compile(
    r"\b("
    r"clip\w*|klip\w*|video\w*|shorts\b|reel\w*|tik ?tok\w*|you ?tube\w*|insta\w*|twitch|kick|facebook|"
    r"promo\w*|reklam\w*|hirdetes\w*|nyeremeny\w*|giveaway|kampany\w*|campaign\w*|ugc\b|"
    r"edit\w*|szerkeszt\w*|vag\w*|trim\w*|monta[zg]\w*|intro|outro|b-?roll|transition\w*|atmenet\w*|"
    r"caption\w*|subtitle\w*|felirat\w*|hook\w*|cta\b|nyito\w*|forgatokonyv\w*|narrat\w*|"
    r"cover(?!\s+letter)\w*|borito\w*|thumbnail\w*|image\w*|photo\w*|picture\w*|foto\w*|logo\w*|sticker\w*|matrica\w*|"
    r"kepszerkeszt\w*|kepkocka\w*|keparany\w*|kepet\b|"
    r"brand\w*|marka\w*|arculat\w*|szin\w*|color\w*|colour\w*|lut\b|blur|pixelat\w*|elmos\w*|kitakar\w*|"
    r"audio\w*|sound\w*|voice\w*|hang\w*|narraci\w*|beszed\w*|zene\w*|music\w*|dal\w*|song\w*|bpm|refren\w*|chorus|"
    r"duck\w*|lufs|studio|sfx|effekt\w*|effect\w*|zoom|shake|flash|speed|lassit\w*|gyorsit\w*|"
    r"stream\w*|podcast\w*|vod\b|csatorna\w*|channel\w*|poszt\w*|publish\w*|feltolt\w*|utemez\w*|schedule\w*|"
    r"capture\w*|telefon\w*|phone|safari|weboldal\w*|webpage|frame\w*|kocka\w*|fps|9:16|16:9|1:1|4:5|"
    r"algoritmus\w*|algorithm\w*|creator\w*|tartalomgyart\w*|nezo\w*|viewer\w*|"
    r"undo|vissza|torol\w*|delete|preview|proba|clippy|stat\w*|nezettseg|views|retention|megtartas"
    r")\b|\b(?:ad|ads)\s+(?:about|for|copy|hook|script|video|creative|campaign)\b"
    r"|\bscript\s+(?:for\s+)?(?:a\s+|an\s+|my\s+|our\s+|this\s+)?(?:\d+\s*(?:s|sec|second|seconds|mp)\s+)?(?:ad|video|clip|promo|short|reel|tiktok|youtube|intro|hook)\b",
    re.I,
)

OFF_TOPIC_RE = re.compile(
    r"\b("
    r"write\s+(?:me\s+)?(?:a\s+|an\s+)?(?:\w+\s+)?(?:python|javascript|typescript|java|c\+\+|rust|golang|sql|html|css|bash|powershell|code|function|class|program|website|essay|poem|novel|email|letter|resume|cv|cover\s+letter|homework)|"
    r"(?:python|bash|shell|javascript|node|powershell|automation)\s+script|"
    r"fix\s+(?:my|this)\s+(?:code|bug|python|javascript|sql|program)|"
    r"solve\s+(?:this\s+)?(?:math|equation|integral|derivative|homework|problem)|"
    r"recipe\s+for|how\s+to\s+cook|diagnose\s+(?:my|this)|medical\s+advice|legal\s+advice|tax\s+advice|"
    r"cover\s+letter|resume|curriculum\s+vitae|stock\s+pick|crypto\s+price|weather\s+in|capital\s+of|who\s+is\s+the\s+president|"
    r"translate\s+this\s+(?:document|email|essay)|"
    r"irj\s+(?:nekem\s+)?(?:egy\s+)?(?:\w+\s+)?(?:kodot|python|javascript|programot|scriptet|weboldalt|esszet|verset|meset|e-?mailt|levelet|oneletrajzot|hazi\s*feladatot|receptet)|"
    r"programoz\w*|kodolj\w*|debuggol\w*|matek\s*hazi|egyenlet\w*|recept\w*|"
    r"orvosi\s*tanacs|gyogyszer\w*|betegseg\w*\s*tunet|jogi\s*tanacs|befektet\w*\s*tanacs|idojaras\w*|"
    r"utazas\w*\s*terv|repulojegy|szalloda|hazi\s*feladat|dolgozat\w*|szakdolgozat\w*|oneletrajz\w*|forditsd\s+le\s+ezt\s+a\s+levelet"
    r")\b",
    re.I,
)


@dataclass(frozen=True)
class SafetyVerdict:
    allowed: bool
    category: str = ""
    reason_key: str = ""


def _fold(text: str) -> str:
    raw = unquote(text or "")
    nfkd = unicodedata.normalize("NFKD", raw.lower())
    plain = "".join(c for c in nfkd if not unicodedata.combining(c))
    return plain


def _fold_leet(text: str) -> str:
    return _fold(text).translate(LEET)


def _host_matches_blocked(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return False
    return any(h == d or h.endswith("." + d) for d in ADULT_DOMAINS)


def check_url(url: str) -> SafetyVerdict:
    """Blocks URLs pointing to adult, pornographic, gore or abuse domains/paths."""
    raw = (url or "").strip()
    if not raw:
        return SafetyVerdict(True)
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if _host_matches_blocked(host):
        return SafetyVerdict(False, "pornography", "error.safety_pornography")
    host_and_path = _fold(f"{parts.netloc}{parts.path}")
    if CSAM_RE.search(host_and_path):
        return SafetyVerdict(False, "csam", "error.safety_abuse")
    if (URL_ADULT_TOKEN_RE.search(host_and_path)
            or (URL_GORE_TOKEN_RE.search(host_and_path) and not AL_GORE_RE.search(host_and_path))
            or PORN_RE.search(host_and_path)):
        return SafetyVerdict(False, "pornography", "error.safety_pornography")
    if ABUSE_RE.search(host_and_path):
        return SafetyVerdict(False, "abuse", "error.safety_abuse")
    return SafetyVerdict(True)


def check_text(text: str) -> SafetyVerdict:
    """Checks user prompts, filenames, titles or scripts for pornography, CSAM or abuse/violence."""
    if not text or not text.strip():
        return SafetyVerdict(True)
    for variant in (_fold(text), _fold_leet(text)):
        if CSAM_RE.search(variant):
            return SafetyVerdict(False, "csam", "error.safety_abuse")
        if PORN_RE.search(variant):
            return SafetyVerdict(False, "pornography", "error.safety_pornography")
        if ABUSE_RE.search(variant):
            return SafetyVerdict(False, "abuse", "error.safety_abuse")
    return SafetyVerdict(True)


def check_urls_in_text(text: str) -> SafetyVerdict:
    for match in re.findall(r"https?://[^\s<>\"']+", text or "", flags=re.I):
        verdict = check_url(match)
        if not verdict.allowed:
            return verdict
    return SafetyVerdict(True)


def check_metadata(title: str = "", description: str = "", tags: Sequence[str] = (),
                   age_limit: int | None = None) -> SafetyVerdict:
    """Checks video metadata (title, description, tags) before processing."""
    blob = " ".join(x for x in (title, description, " ".join(str(t) for t in (tags or ()))) if x)
    verdict = check_text(blob)
    if not verdict.allowed:
        return verdict
    if age_limit is not None and age_limit >= 18:
        folded = _fold(blob)
        if re.search(r"\b(18\+|onlyfans|nude|naked|erotic|erotik|strip|camgirl|sex|szex|gore)\b", folded):
            return SafetyVerdict(False, "pornography", "error.safety_pornography")
    return SafetyVerdict(True)


def check_transcript(text: str) -> SafetyVerdict:
    """Checks long spoken transcripts for unambiguous CSAM, explicit adult production or real-world abuse footage
    without false-positive aborts on gaming slang, sports metaphors or podcast discussions."""
    if not text or not text.strip():
        return SafetyVerdict(True)
    for variant in (_fold(text), _fold_leet(text)):
        if CSAM_RE.search(variant):
            return SafetyVerdict(False, "csam", "error.safety_abuse")
        if TRANSCRIPT_PORN_RE.search(variant):
            return SafetyVerdict(False, "pornography", "error.safety_pornography")
        if TRANSCRIPT_ABUSE_RE.search(variant):
            return SafetyVerdict(False, "abuse", "error.safety_abuse")
    return SafetyVerdict(True)


def check_scope(message: str, *, has_media: bool = False, has_url: bool = False,
                has_active_context: bool = False) -> SafetyVerdict:
    """Rejects requests clearly outside video/promo/audio/image editing (coding, homework, recipes, medical, etc.)."""
    if has_media or has_url:
        return SafetyVerdict(True)
    folded = _fold(message or "")
    if not folded.strip():
        return SafetyVerdict(True)
    if OFF_TOPIC_RE.search(folded):
        return SafetyVerdict(False, "off_topic", "error.off_topic")
    if MEDIA_SCOPE_RE.search(folded):
        return SafetyVerdict(True)
    if not has_active_context and len(folded.split()) >= 12:
        if re.search(r"\b(explain|miert|mi az a|how does|write me|irj nekem|summarize|foglald ossze|recommend|ajanlj)\b", folded):
            return SafetyVerdict(False, "off_topic", "error.off_topic")
    return SafetyVerdict(True)


def check_promo_plan(plan) -> SafetyVerdict:
    """Checks every user-facing text and URL inside a PromoPlan (object or dict)."""
    data = plan.model_dump() if hasattr(plan, "model_dump") else (plan if isinstance(plan, dict) else {})
    chunks: list[str] = [
        str(data.get("title") or ""),
        str(data.get("description") or ""),
        " ".join(str(h) for h in (data.get("hashtags") or ())),
        str(data.get("deadline") or ""),
        str(data.get("not_affiliated_note") or ""),
    ]
    if data.get("rules_url"):
        uv = check_url(str(data["rules_url"]))
        if not uv.allowed:
            return uv
    if isinstance(data.get("music"), dict):
        chunks.append(str(data["music"].get("credit") or ""))
    for scene in data.get("scenes") or ():
        if not isinstance(scene, dict):
            continue
        chunks.append(str(scene.get("say") or ""))
        if isinstance(scene.get("overlay"), dict):
            chunks.append(str(scene["overlay"].get("title") or ""))
            chunks.append(str(scene["overlay"].get("text") or ""))
        for pb in scene.get("panels") or ():
            if isinstance(pb, dict):
                chunks.extend(str(x) for x in (pb.get("top_lines") or ()))
                chunks.extend(str(x) for x in (pb.get("bottom_lines") or ()))
        for hc in scene.get("step_headers") or ():
            if isinstance(hc, dict):
                chunks.append(str(hc.get("label") or ""))
        vis = scene.get("visual") if isinstance(scene.get("visual"), dict) else {}
        cl = vis.get("closing") if isinstance(vis.get("closing"), dict) else {}
        if cl:
            chunks.extend(str(x) for x in (cl.get("headline_lines") or ()))
            chunks.append(str(cl.get("url_text") or ""))
            chunks.append(str(cl.get("cta_panel") or ""))
            chunks.extend(str(x) for x in (cl.get("cta_lines") or ()))
            chunks.extend(str(x) for x in (cl.get("legal_lines") or ()))
    return check_text("\n".join(c for c in chunks if c))


def require_safe_url(url: str) -> str:
    verdict = check_url(url)
    if not verdict.allowed:
        raise ClippyError(key=verdict.reason_key)
    return url


def require_safe_text(text: str) -> str:
    uv = check_urls_in_text(text)
    if not uv.allowed:
        raise ClippyError(key=uv.reason_key)
    verdict = check_text(text)
    if not verdict.allowed:
        raise ClippyError(key=verdict.reason_key)
    return text


def require_safe_metadata(title: str = "", description: str = "", tags: Sequence[str] = (),
                          age_limit: int | None = None) -> None:
    verdict = check_metadata(title, description, tags, age_limit)
    if not verdict.allowed:
        raise ClippyError(key=verdict.reason_key)


def require_safe_transcript(text: str) -> str:
    verdict = check_transcript(text)
    if not verdict.allowed:
        raise ClippyError(key=verdict.reason_key)
    return text


def require_safe_promo_plan(plan) -> None:
    verdict = check_promo_plan(plan)
    if not verdict.allowed:
        raise ClippyError(key=verdict.reason_key)
