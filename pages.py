"""HTML for the library screen and the book page, including their styles and scripts.

The reader has no template engine or static files: ``ebook_reader.py`` calls
:func:`page_html` on every ``GET /`` or ``GET /library`` and sends back the
complete document it returns, with the CSS and JavaScript inlined.

There are two screens:

* **Library** (no book open): local books, a PDF upload form, a Project
  Gutenberg browser, a free-conversation language tutor, and the study list.
  Its JavaScript talks to the server's JSON endpoints (``/upload-pdf``,
  ``/gutenberg-books``, ``/language-chat``, ``/language-stats``,
  ``/study-items``, ``/open-gutenberg``, and the catalog refresh routes).
* **Book page**: the current page of sentences, a chapter list, a position
  slider, a zoom slider, and a chat sidebar backed by ``/chat`` and
  ``/clarify``. Navigation (``/next``, ``/seek``, ``/resize``, ``/reset``) uses
  ordinary HTML form posts that redirect back to ``/``.

Because the page bodies are Python f-strings, literal ``{`` and ``}`` in the
embedded CSS/JS are doubled (``{{`` / ``}}``); single braces are Python
substitutions. Any text that comes from a book or the catalog is passed
through :func:`html.escape` before being inserted.
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from urllib.parse import quote

from sentence_reader import SentenceReader
from library import MAX_PDF_UPLOAD_BYTES, PDF_UPLOAD_LANGUAGES
from study import PRACTICE_LANGUAGES, study_language_for_book


# Color schemes the learner can pick from the toolbar: (value, label). The
# value is stored in localStorage and set as <html data-theme="...">; "system"
# is resolved by THEME_HEAD to "paper" or "dark" from the OS setting.
THEMES = [("paper", "Paper"), ("light", "Light"), ("sepia", "Sepia"), ("dark", "Dark"), ("system", "Match system")]

# Shared stylesheet for both screens, inserted into each page's <style> tag.
# It is a plain (non-f) string, so its braces are single. Every color comes
# from a custom property: :root holds the default "paper on a desk" palette and
# each [data-theme] block overrides it (--shadow is an "R G B" triple so
# shadows can add their own alpha). --reader-size (the book text size) is
# overwritten by the book page's zoom script. The trailing @media block adapts
# the reader layout and chat sidebar for narrow screens.
STYLE = """
:root { color-scheme:light; --ink:#29251f; --muted:#81796e; --accent:#7a4d34; --text-2:#39342e;
        --paper:#fffdf8; --desk:#ddd5c8; --edge:#e8e1d6; --card:#fff; --tint:#f4ece1;
        --panel:#f8f4ec; --panel-border:#c7bdaf; --field-bg:#fdfbf7; --field-border:#b9afa1;
        --bar-bg:#302d29; --bar-ink:#f7f2e9; --bar-muted:#d1c8ba;
        --btn-bg:#754a34; --btn-hover:#5f3927; --btn-border:#65412e; --btn-ink:#fffaf3;
        --quiet-ink:#514a41; --quiet-border:#aa9f90; --quiet-hover:#eee7dc; --highlight:#f4dfaa;
        --error-ink:#7b251c; --error-bg:#fff0ed; --error-border:#e5b5ad;
        --ok-ink:#3d4a3a; --ok-bg:#f1f5ec; --ok-border:#cfdcc5; --clarify-bg:#fbf3e4; --clarify-border:#dcc7a6;
        --shadow:50 41 30; --reader-size:24px; }
:root[data-theme="light"] { --ink:#1f2328; --muted:#687079; --accent:#2f5d8a; --text-2:#2f363d;
        --paper:#fff; --desk:#e9ecef; --edge:#e1e5e9; --card:#fff; --tint:#eef3f8;
        --panel:#f6f8fa; --panel-border:#cfd6dd; --field-bg:#fff; --field-border:#bac2ca;
        --bar-bg:#24292f; --bar-ink:#f6f8fa; --bar-muted:#b6bfc8;
        --btn-bg:#2f5d8a; --btn-hover:#244a6f; --btn-border:#244a6f; --btn-ink:#fff;
        --quiet-ink:#3d4650; --quiet-border:#a9b1ba; --quiet-hover:#e6ebf0; --highlight:#fde68a;
        --clarify-bg:#f2f6fb; --clarify-border:#c4d3e4; --shadow:31 35 40; }
:root[data-theme="sepia"] { --ink:#5b4636; --muted:#8a7660; --accent:#8b5a2b; --text-2:#5b4636;
        --paper:#f4ecd8; --desk:#d8caab; --edge:#e0d2b4; --card:#f8f1df; --tint:#ebdfc3;
        --panel:#efe5cc; --panel-border:#cbb995; --field-bg:#f8f1df; --field-border:#bfae8c;
        --bar-bg:#4a3b2c; --bar-ink:#f4ecd8; --bar-muted:#cdbb9c;
        --btn-bg:#8b5a2b; --btn-hover:#6f4620; --btn-border:#6f4620; --btn-ink:#fdf8ec;
        --quiet-ink:#5b4636; --quiet-border:#b19d79; --quiet-hover:#e6d9bb; --highlight:#e8cd85;
        --clarify-bg:#f1e3c4; --clarify-border:#d2b98b; --shadow:74 59 44; }
:root[data-theme="dark"] { color-scheme:dark; --ink:#e8e1d5; --muted:#a39a8c; --accent:#d9a273; --text-2:#d8d0c3;
        --paper:#262320; --desk:#1a1816; --edge:#3a3530; --card:#2d2a26; --tint:#332e28;
        --panel:#221f1c; --panel-border:#433d36; --field-bg:#1f1d1a; --field-border:#564e45;
        --bar-bg:#100f0e; --bar-ink:#efe8dc; --bar-muted:#a89f92;
        --btn-bg:#94593a; --btn-hover:#a9693f; --btn-border:#7a482e; --btn-ink:#fffaf3;
        --quiet-ink:#d2c9bb; --quiet-border:#5f574d; --quiet-hover:#35302b; --highlight:#5a4820;
        --error-ink:#f2b8ad; --error-bg:#3a211d; --error-border:#6e3a31;
        --ok-ink:#c5d8b8; --ok-bg:#232c1f; --ok-border:#44563a; --clarify-bg:#322919; --clarify-border:#6b5534;
        --shadow:0 0 0; }
* { box-sizing:border-box; }
input, select, textarea { color:var(--ink); }
.toolbar-end { display:flex; align-items:center; gap:16px; }
.theme-picker { display:flex; align-items:center; gap:6px; color:var(--bar-muted); font-size:12px; }
.theme-picker select { padding:4px 6px; color:var(--bar-ink); background:var(--bar-bg); border:1px solid var(--bar-muted);
                       border-radius:5px; font:12px system-ui,sans-serif; }
body { margin:0; min-height:100vh; background:var(--desk); color:var(--ink);
       font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }
.toolbar { min-height:66px; display:flex; align-items:center; justify-content:space-between;
           gap:18px; padding:12px max(22px,calc((100vw - 1060px)/2));
           color:var(--bar-ink); background:var(--bar-bg); }
.brand { color:inherit; font-size:13px; font-weight:650; letter-spacing:.12em; text-decoration:none; text-transform:uppercase; }
.bookline { color:var(--bar-muted); font-size:13px; text-align:right; }
.toolbar-links { display:flex; gap:20px; align-items:center; }
.study-controls { display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin:12px 0 4px; }
.study-controls select, .study-controls input { padding:9px; border:1px solid var(--field-border); border-radius:6px; background:var(--field-bg);
                         font:14px system-ui,sans-serif; }
.study-controls input { flex:1 1 160px; min-width:0; }
.study-tabs { display:flex; gap:6px; }
.study-tabs button { padding:8px 13px; }
.study-items { list-style:none; margin:10px 0 0; padding:0; display:grid; gap:7px; }
.study-items details { background:var(--card); border:1px solid var(--edge); border-radius:6px; }
.study-items summary { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 10px; padding:10px 12px; cursor:pointer; }
.study-name { font:600 16px Georgia,serif; color:var(--ink); }
.study-meta { color:var(--muted); font-size:12px; }
.study-badge { margin-left:auto; padding:2px 8px; border-radius:10px; color:var(--accent); background:var(--tint); font-size:11px; font-weight:600; }
.study-body { padding:0 12px 12px; font-size:13px; color:var(--text-2); }
.study-body h3 { margin:10px 0 4px; color:var(--muted); font:600 11px system-ui,sans-serif; letter-spacing:.08em; text-transform:uppercase; }
.study-body ul { margin:0; padding-left:18px; } .study-body li { margin:3px 0; }
.study-body time { color:var(--muted); font-size:11px; }
.study-evidence { margin:0; padding:7px 10px; border-left:3px solid var(--accent); background:var(--tint); font-style:italic; }
.desk { min-height:calc(100vh - 66px); padding:34px 20px 44px; }
.bookpage { width:min(790px,100%); min-height:min(780px,calc(100vh - 145px)); margin:0 auto;
            padding:clamp(38px,8vw,84px) clamp(28px,9vw,94px) 28px; display:flex; flex-direction:column;
            background:var(--paper); border:1px solid var(--edge); border-radius:3px;
            box-shadow:0 18px 50px rgb(var(--shadow) / .19),0 2px 5px rgb(var(--shadow) / .09); }
.running-title { color:var(--muted); font:11px/1.4 system-ui,sans-serif; letter-spacing:.13em;
                 text-align:center; text-transform:uppercase; }
.chapter { margin:25px 0 30px; color:var(--accent); font:13px/1.5 system-ui,sans-serif;
           text-align:center; letter-spacing:.07em; }
.reading { flex:1; font-family:Georgia,'Palatino Linotype','Book Antiqua',serif;
           font-size:var(--reader-size); line-height:1.78; letter-spacing:.005em; }
.reading p { margin:0 0 1.15em; text-indent:1.15em; }
.reading p:first-child { text-indent:0; }
.folio { margin-top:30px; padding-top:14px; color:var(--muted); border-top:1px solid var(--edge);
         text-align:center; font:12px/1.4 system-ui,sans-serif; }
.controls { width:min(790px,100%); margin:20px auto 0; display:flex; align-items:center;
            justify-content:center; gap:12px; flex-wrap:wrap; color:var(--text-2); }
.controls label { font-size:13px; }
input[type=number] { width:70px; padding:9px 8px; border:1px solid var(--field-border); border-radius:6px;
                      background:var(--field-bg); font:15px system-ui,sans-serif; }
input[type=range] { width:min(180px,32vw); accent-color:var(--accent); }
button { padding:10px 17px; border:1px solid var(--btn-border); border-radius:6px; color:var(--btn-ink);
         background:var(--btn-bg); font:600 14px system-ui,sans-serif; cursor:pointer; }
button:hover { background:var(--btn-hover); }
button:disabled { opacity:.45; cursor:default; }
.quiet { color:var(--quiet-ink); background:transparent; border-color:var(--quiet-border); }
.quiet:hover { background:var(--quiet-hover); }
.status { flex-basis:100%; color:var(--muted); text-align:center; font-size:12px; }
.library { width:min(790px,100%); margin:auto; display:grid; gap:12px; }
.reader-layout { width:min(1120px,100%); margin:auto; display:grid; grid-template-columns:minmax(0,790px);
                 gap:12px; align-items:start; justify-content:center; }
.reader-layout.chat-open { grid-template-columns:minmax(0,790px) minmax(280px,360px); }
.reader-layout.chat-open .toc-toggle,.reader-layout.chat-open .toc,.reader-layout.chat-open .book-column { grid-column:1; }
.reader-layout.chat-open .chat-sidebar { grid-column:2; grid-row:1 / span 3; }
.toc { position:sticky; top:16px; max-height:calc(100vh - 32px); overflow:auto; padding:16px 13px;
       background:var(--panel); border:1px solid var(--panel-border); border-radius:6px; }
.toc[hidden] { display:none; }
.toc-toggle { display:block; margin:0 auto 12px; }
.toc h2 { margin:0 0 10px; color:var(--muted); font:11px system-ui,sans-serif; letter-spacing:.12em;
          text-transform:uppercase; }
.toc form { margin:0; }
.toc button { width:100%; padding:8px 7px; border:0; border-radius:4px; color:var(--ink); background:transparent;
              text-align:left; font:13px/1.35 system-ui,sans-serif; }
.toc button:hover,.toc button[aria-current="location"] { color:var(--btn-ink); background:var(--btn-bg); }
.book-column { min-width:0; }
.sidebar-toggle { position:fixed; z-index:5; right:18px; top:78px; }
.chat-sidebar { position:sticky; top:16px; height:calc(100vh - 32px); min-height:420px; display:flex;
                flex-direction:column; overflow:hidden; background:var(--panel); border:1px solid var(--panel-border);
                border-radius:8px; box-shadow:0 10px 30px rgb(var(--shadow) / .1); }
.chat-sidebar[hidden] { display:none; }
.chat-header { padding:15px 16px 12px; display:flex; align-items:center; justify-content:space-between;
               border-bottom:1px solid var(--edge); }
.chat-header h2 { margin:0; font-size:16px; }
.chat-context { margin:12px 14px 0; padding:10px 12px; color:var(--text-2); background:var(--paper);
                border-left:3px solid var(--accent); border-radius:3px; font:13px/1.5 Georgia,serif; }
.chat-context:empty { display:none; }
.chat-log { flex:1; overflow:auto; padding:14px; display:flex; flex-direction:column; gap:10px; }
.chat-message { max-width:92%; padding:10px 12px; border-radius:10px; font-size:13px; white-space:pre-wrap; }
.chat-message.user { align-self:flex-end; color:var(--btn-ink); background:var(--btn-bg); }
.chat-message.agent { align-self:flex-start; color:var(--text-2); background:var(--card); border:1px solid var(--edge); }
.chat-message.error { align-self:flex-start; color:var(--error-ink); background:var(--error-bg); border:1px solid var(--error-border); }
.chat-message.feedback { align-self:flex-start; color:var(--ok-ink); background:var(--ok-bg); border:1px solid var(--ok-border); }
.chat-message.feedback strong { display:block; margin-bottom:3px; font-size:11px; letter-spacing:.06em; text-transform:uppercase; }
.chat-message.notice { align-self:center; max-width:100%; padding:6px 10px; color:var(--accent); background:transparent; font-size:12px; font-weight:600; }
.chat-message.clarify { align-self:flex-start; color:var(--text-2); background:var(--clarify-bg); border:1px solid var(--clarify-border); }
.clarify-options { margin-top:8px; display:flex; flex-wrap:wrap; gap:6px; }
.clarify-options button { padding:6px 10px; font-size:12px; color:var(--quiet-ink); background:var(--card); border-color:var(--quiet-border); }
.clarify-options button:hover:not(:disabled) { color:var(--btn-ink); background:var(--btn-bg); }
.clarify-options button.chosen { color:var(--btn-ink); background:var(--btn-bg); opacity:1; }
.chat-form { padding:12px; display:flex; gap:8px; border-top:1px solid var(--edge); }
.chat-form textarea { flex:1; min-width:0; min-height:44px; max-height:120px; resize:vertical; padding:10px;
                      border:1px solid var(--field-border); border-radius:6px; background:var(--field-bg); font:14px/1.4 system-ui,sans-serif; }
.chat-form button { padding:9px 12px; align-self:flex-end; }
.reading p { cursor:pointer; border-radius:3px; transition:background .12s ease; }
.reading p:hover { background:var(--tint); }
.reading p.selected-sentence { background:var(--highlight); box-shadow:0 0 0 3px var(--highlight); }
.book-position { width:min(790px,100%); margin:0 auto 12px; padding:10px 16px; display:flex; align-items:center;
                 gap:12px; background:var(--panel); border:1px solid var(--panel-border); border-radius:6px; color:var(--quiet-ink);
                 font-size:12px; }
.book-position input { flex:1; min-width:80px; accent-color:var(--accent); }
.book-choice { width:100%; display:flex; flex-direction:column; gap:4px; text-align:left;
              color:var(--ink); background:var(--paper); border:1px solid var(--panel-border);
              box-shadow:0 5px 14px rgb(var(--shadow) / .07); }
.book-choice:hover { color:var(--btn-ink); background:var(--btn-bg); }
.book-choice span { font-weight:400; opacity:.8; }
.empty { width:min(790px,100%); margin:auto; padding:50px 25px; background:var(--paper);
         text-align:center; color:var(--muted); }
@media(max-width:600px) {
 .toolbar { min-height:58px; padding:10px 16px; } .desk { padding:14px 10px 30px; }
 .bookpage { min-height:calc(100vh - 150px); padding:38px 25px 24px; }
 .controls { gap:9px; } .status { margin-top:3px; }
 .reader-layout { display:flex; flex-direction:column; gap:12px; }
 .toc { position:static; width:100%; max-height:180px; }
 .reader-layout.chat-open { display:flex; flex-direction:column; }
 .chat-sidebar { position:fixed; z-index:4; inset:68px 0 0; height:auto; min-height:0; border-radius:10px 10px 0 0; }
 .sidebar-toggle { right:12px; top:66px; }
}
"""

# Runs in <head> before the body is drawn, so a saved dark theme never flashes
# the light one. Exposes applyTheme() for the picker script below.
THEME_HEAD = """<script>
function applyTheme(choice){const dark=window.matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme=choice==='system'?(dark?'dark':'paper'):choice;}
let themeChoice='paper';try{themeChoice=localStorage.getItem('reader-theme')||'paper';}catch(e){}
applyTheme(themeChoice);
</script>"""

# Toolbar control for choosing a color scheme; shown on both screens.
THEME_PICKER = ('<label class="theme-picker">Theme <select id="theme-select" aria-label="Color scheme">'
                + "".join(f'<option value="{value}">{label}</option>' for value, label in THEMES)
                + '</select></label>')

# Syncs the picker with the saved choice, saves changes, and follows OS
# light/dark switches while "Match system" is selected.
THEME_SCRIPT = """<script>
(()=>{const select=document.getElementById('theme-select');
  if([...select.options].some(option=>option.value===themeChoice))select.value=themeChoice;
  select.addEventListener('change',()=>{themeChoice=select.value;applyTheme(themeChoice);
    try{localStorage.setItem('reader-theme',themeChoice);}catch(e){}});
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{if(themeChoice==='system')applyTheme('system');});
})();
</script>"""


def page_html(reader: SentenceReader | None, batch: list[dict], requested_k: int,
              books: list[tuple[Path, str, str, str, str]], start: int = 0,
              catalog_languages: list[dict] | None = None) -> str:
    """Render the full HTML document for the library screen or the book page.

    Args:
        reader: The open book, or None to render the library screen. When
            None, ``batch``, ``requested_k`` and ``start`` are ignored.
        batch: Sentence records to display on the current page (an empty
            list renders the end-of-book message and disables "Next page").
        requested_k: Sentences per page the learner chose (1-10); used for
            hidden form fields and to position the zoom slider
            (zoom = 11 - k, the inverse of the server's mapping).
        books: Library entries ``(path, title, author, language,
            difficulty)`` from ``library.discover_books``; language and
            difficulty are shown as badges. On the library screen each becomes a
            button whose value is its index in this list, which the
            server's ``/open`` handler uses to look the book up.
        start: Index of the first displayed sentence, used for the position
            slider.
        catalog_languages: Gutenberg catalog languages as dicts with
            ``code``, ``name`` and ``count`` keys (from
            ``gutenberg_catalog.languages``). Empty/None means the offline
            catalog is not installed, and the page offers to download it.

    Returns:
        A complete ``<!doctype html>`` document as a string.

    Note:
        The library template nests an f-string with backslash-escaped quotes
        inside a replacement field, which requires Python 3.12+ (PEP 701).
    """
    if reader is None:
        # ---- Library screen ----
        if books:
            choices = []
            for index, (path, title, author, language, difficulty) in enumerate(books):
                # Subtitle shows the author and the containing folder name,
                # skipping whichever is empty, joined with a middle dot.
                detail = " · ".join(item for item in (author, path.parent.name) if item)
                # Badges: the language's display name ("es" -> "Spanish", or
                # the raw value if unsupported) and the difficulty, colored
                # by level; books without a rating get a muted "Unrated".
                language_name = study_language_for_book(language) or language
                badges = (f'<b class="badge badge-language">{escape(language_name)}</b>' if language_name else '')
                badges += (f'<b class="badge badge-{difficulty}">{difficulty.capitalize()}</b>' if difficulty
                           else '<b class="badge badge-unrated">Unrated</b>')
                choices.append(
                    f'<button class="book-choice" type="submit" name="book" value="{index}">'
                    f'<em class="book-head"><strong>{escape(title)}</strong><i class="badges">{badges}</i></em>'
                    f'<span>{escape(detail)}</span></button>'
                )
            # One form for all books: whichever button is clicked submits its
            # own name="book" value, so a single /open handler suffices.
            content = f'<form class="library" method="post" action="/open">{"".join(choices)}</form>'
        else:
            content = '<div class="empty">No local books yet. Upload a PDF or search Project Gutenberg below.</div>'
        # Python values substituted into the library template below:
        #   STYLE plus library-only CSS; {content} (the book list); the upload
        #   language list from PDF_UPLOAD_LANGUAGES (rendered as "A, B, or C"
        #   and as <option>s); the Gutenberg language <select>, or a
        #   "Download catalog" prompt when catalog_languages is empty; the
        #   study-list language options from PRACTICE_LANGUAGES; and, in the
        #   script, MAX_PDF_UPLOAD_BYTES for the client-side size check.
        # The practice-language <option>s are hard-coded and should be kept
        # in step with study.PRACTICE_LANGUAGES.
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Choose a book</title>
<style>{STYLE}
.library {{ width:min(790px,100%); margin:0 auto 28px; display:grid; gap:10px; }}
.book-choice {{ width:100%; padding:14px 18px; text-align:left; }}
.book-choice span {{ display:block; margin-top:3px; color:var(--muted); opacity:1; font-size:12px; font-weight:400; }}
.book-choice:hover span {{ color:var(--btn-ink); opacity:.8; }}
.book-head {{ display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; font-style:normal; }}
.book-head strong {{ font-weight:inherit; }}
.badges {{ display:flex; gap:6px; flex-shrink:0; font-style:normal; }}
.badge {{ padding:2px 9px; border:1px solid; border-radius:999px; font-size:11px; font-weight:600;
         letter-spacing:.02em; text-transform:uppercase; }}
.badge-language {{ color:var(--accent); background:var(--tint); border-color:var(--panel-border); }}
.badge-easy {{ color:var(--ok-ink); background:var(--ok-bg); border-color:var(--ok-border); }}
.badge-medium {{ color:var(--ink); background:var(--clarify-bg); border-color:var(--clarify-border); }}
.badge-hard {{ color:var(--error-ink); background:var(--error-bg); border-color:var(--error-border); }}
.badge-unrated {{ color:var(--muted); background:transparent; border-color:var(--edge); font-weight:400; }}
.gutenberg {{ width:min(790px,100%); margin:26px auto; padding:22px; background:var(--paper);
              border:1px solid var(--edge); border-radius:8px; box-shadow:0 8px 24px rgb(var(--shadow) / .09); }}
.gutenberg h2 {{ margin:0 0 12px; color:var(--accent); font:600 20px Georgia,serif; }}
.language-row {{ display:flex; align-items:center; gap:9px; flex-wrap:wrap; }}
.language-row select {{ min-width:min(300px,100%); padding:10px; border:1px solid var(--field-border); border-radius:6px;
                         background:var(--field-bg); font:15px system-ui,sans-serif; }}
#gutenberg-search {{ flex:1 1 100%; min-width:0; padding:10px 12px; border:1px solid var(--field-border); border-radius:6px;
                     background:var(--field-bg); color:var(--ink); font:15px system-ui,sans-serif; }}
.results {{ display:grid; gap:8px; margin-top:14px; }}
.result {{ display:flex; flex-direction:column; align-items:flex-start; gap:3px; width:100%; text-align:left;
           color:var(--ink); background:var(--card); border-color:var(--edge); }}
.result:hover {{ background:var(--tint); }}
.result small {{ color:var(--muted); font-weight:400; }}
.search-status {{ margin-top:10px; color:var(--muted); font-size:13px; }}
.upload-form {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px 14px; align-items:end; }}
.upload-form label {{ display:flex; flex-direction:column; gap:4px; font-size:13px; color:var(--muted); }}
.upload-form input[type=text], .upload-form select {{ padding:9px; border:1px solid var(--field-border); border-radius:6px;
                         background:var(--field-bg); font:15px system-ui,sans-serif; }}
.upload-form input[type=file] {{ font:14px system-ui,sans-serif; }}
.language-agent {{ width:min(790px,100%); margin:0 auto 26px; padding:22px; background:var(--paper);
              border:1px solid var(--edge); border-radius:8px; box-shadow:0 8px 24px rgb(var(--shadow) / .09); }}
.language-agent h2 {{ margin:0 0 6px; color:var(--accent); font:600 20px Georgia,serif; }}
.language-agent select {{ padding:9px; border:1px solid var(--field-border); border-radius:6px; background:var(--field-bg); }}
.language-agent .chat-log {{ height:210px; margin:12px 0; padding:10px; background:var(--panel); border:1px solid var(--edge); border-radius:6px; }}
.language-agent .chat-form {{ padding:0; border:0; }}
</style>{THEME_HEAD}</head><body><header class="toolbar"><div class="brand">Library</div>
<div class="toolbar-end"><div class="bookline">Choose a book to read</div>{THEME_PICKER}</div></header><main class="desk">
{content}<section class="gutenberg" id="upload-section"><h2>Add a book from a PDF</h2>
<p>Upload a book PDF in {", ".join(list(PDF_UPLOAD_LANGUAGES)[:-1])}, or {list(PDF_UPLOAD_LANGUAGES)[-1]}. It is converted to the reader's format, saved to your library, and opened.</p>
<form class="upload-form" id="upload-form">
<label>PDF file<input type="file" id="upload-file" accept="application/pdf,.pdf" required></label>
<label>Language<select id="upload-language"><option value="">Detect automatically</option>{"".join(f'<option value="{name}">{name}</option>' for name in PDF_UPLOAD_LANGUAGES)}</select></label>
<label>Title (optional)<input type="text" id="upload-title" maxlength="300" placeholder="Detected from the PDF"></label>
<label>Author (optional)<input type="text" id="upload-author" maxlength="300" placeholder="Detected from the PDF"></label>
<button type="submit">Upload and convert</button></form>
<div id="upload-status" class="search-status" aria-live="polite"></div></section>
<section class="gutenberg"><h2>Browse Project Gutenberg</h2>
{f'<div class="language-row"><input type="search" id="gutenberg-search" maxlength="200" placeholder="Search by title or author" aria-label="Search Project Gutenberg by title or author"><label for="gutenberg-language">Language</label><select id="gutenberg-language"><option value="">All languages</option>{"".join(f"<option value=\"{escape(str(item['code']), quote=True)}\">{escape(str(item['name']))} ({item['count']:,})</option>" for item in (catalog_languages or []))}</select><label for="gutenberg-sort">Order</label><select id="gutenberg-sort"><option value="popular">Popularity (last 30 days)</option><option value="title">Title</option></select><button type="button" id="refresh-catalog">Update catalog</button><button type="button" id="refresh-popularity">Download popularity data (~121 MB)</button></div>' if catalog_languages else '<p>The offline catalog is not installed yet. Download it once to search and browse books.</p><button type="button" id="refresh-catalog">Download catalog</button>'}
<div id="gutenberg-status" class="search-status" aria-live="polite"></div>
<div id="gutenberg-results" class="results"></div></section>
<section class="language-agent"><h2>Practice a language</h2><p>Choose a language and chat with your tutor in that language.</p>
<label for="practice-language">Target language</label> <select id="practice-language">
<option value="Spanish">Spanish</option><option value="French">French</option><option value="German">German</option>
<option value="Italian">Italian</option><option value="Portuguese">Portuguese</option><option value="Japanese">Japanese</option>
<option value="Mandarin Chinese">Mandarin Chinese</option><option value="Korean">Korean</option><option value="English">English</option></select>
<div class="chat-log" id="practice-log" aria-live="polite"></div>
<div class="search-status" id="practice-stats" aria-live="polite">Loading saved terms and concepts…</div>
<form class="chat-form" id="practice-form"><textarea id="practice-question" aria-label="Message to your language tutor" placeholder="Write a message…" required></textarea><button type="submit">Send</button></form>
<div class="search-status" id="practice-status" aria-live="polite"></div></section>
<section class="language-agent" id="study-list"><h2>Study list</h2>
<p>Words and grammar concepts saved while you read and practice. Open an item to see the questions you asked about it.</p>
<div class="study-controls"><label for="study-language">Language</label>
<select id="study-language">{"".join(f'<option value="{name}">{name}</option>' for name in PRACTICE_LANGUAGES)}</select>
<div class="study-tabs"><button type="button" id="study-tab-active" aria-pressed="true">Studying</button>
<button type="button" class="quiet" id="study-tab-learned" aria-pressed="false">Learned</button></div>
<select id="study-type" aria-label="Item type"><option value="">Words and concepts</option><option value="vocabulary">Words only</option><option value="grammar">Concepts only</option></select>
<input type="search" id="study-filter" placeholder="Filter…" aria-label="Filter study items"></div>
<div class="search-status" id="study-status" aria-live="polite"></div>
<ul class="study-items" id="study-items"></ul></section></main>
<script>
const languageSelect=document.getElementById('gutenberg-language');
const searchStatus=document.getElementById('gutenberg-status');
const searchResults=document.getElementById('gutenberg-results');
const practiceForm=document.getElementById('practice-form');const practiceLog=document.getElementById('practice-log');
const practiceQuestion=document.getElementById('practice-question');const practiceStatus=document.getElementById('practice-status');
const practiceStats=document.getElementById('practice-stats');
let practiceHistory=[];
const practiceWelcome={{
  'Spanish':'¡Hola! Soy tu compañero de conversación. Escribe un mensaje para empezar.',
  'French':'Bonjour ! Je suis votre partenaire de conversation. Écrivez un message pour commencer.',
  'German':'Hallo! Ich bin dein Gesprächspartner zum Sprachüben. Schreib eine Nachricht, um anzufangen.',
  'Italian':'Ciao! Sono il tuo compagno di conversazione. Scrivi un messaggio per iniziare.',
  'Portuguese':'Olá! Sou seu parceiro de conversa. Escreva uma mensagem para começar.',
  'Japanese':'こんにちは！会話の練習相手です。メッセージを送って始めましょう。',
  'Mandarin Chinese':'你好！我是你的语言练习伙伴。发条消息就可以开始。',
  'Korean':'안녕하세요! 저는 회화 연습 파트너예요. 메시지를 보내서 시작해 보세요.',
  'English':'Hello! I’m your conversation partner. Send a message to begin.'
}};
function showPracticeWelcome(){{const welcome=document.createElement('div');welcome.className='chat-message agent';welcome.textContent=practiceWelcome[document.getElementById('practice-language').value];practiceLog.replaceChildren(welcome);}}
showPracticeWelcome();
async function loadPracticeStats(){{const language=document.getElementById('practice-language').value;practiceStats.textContent='Loading saved terms and concepts…';
  try{{const response=await fetch('/language-stats?language='+encodeURIComponent(language));const data=await response.json();if(!response.ok)throw new Error(data.error||'Could not load saved terms and concepts.');
    practiceStats.textContent=`${{data.unknown_terms}} terms and ${{data.unknown_concepts}} concepts to learn · ${{data.learned_terms}} terms and ${{data.learned_concepts}} concepts learned`;
  }}catch(error){{practiceStats.textContent=error.message||'Could not load saved terms and concepts.';}}
}}
document.getElementById('practice-language').addEventListener('change',()=>{{practiceHistory=[];showPracticeWelcome();loadPracticeStats();}});
loadPracticeStats();
practiceQuestion.addEventListener('keydown',(event)=>{{
  if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){{event.preventDefault();practiceForm.requestSubmit();}}
}});
practiceForm.addEventListener('submit',async(event)=>{{event.preventDefault();const question=practiceQuestion.value.trim();if(!question)return;
  const language=document.getElementById('practice-language').value;const user=document.createElement('div');user.className='chat-message user';user.textContent=question;practiceLog.appendChild(user);
  practiceQuestion.value='';const pending=document.createElement('div');pending.className='chat-message agent';pending.textContent='Thinking…';practiceLog.appendChild(pending);
  const send=practiceForm.querySelector('button');send.disabled=true;practiceStatus.textContent='';
  try{{const response=await fetch('/language-chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{language,question,history:practiceHistory}})}});const data=await response.json();
    if(!response.ok)throw new Error(data.error||'The chat request failed.');pending.textContent=data.answer;practiceHistory.push({{role:'user',content:question}},{{role:'assistant',content:data.answer}});
    if(data.evaluation){{const feedback=document.createElement('div');feedback.className='chat-message feedback';const label=document.createElement('strong');label.textContent='Feedback';
      feedback.append(label,document.createTextNode(data.evaluation));practiceLog.appendChild(feedback);}}
    const notices=[];for(const item of data.mastered||[])notices.push('✓ Marked learned: '+item.concept);
    if(data.deferred)notices.push('Moved to the end of your study list: '+data.deferred.concept);
    for(const item of data.saved||[])notices.push((item.reactivated?'Back in your study list: ':'Saved to practice later: ')+item.concept+(item.meaning?' ('+item.meaning+')':''));
    for(const text of notices){{const notice=document.createElement('div');notice.className='chat-message notice';notice.textContent=text;practiceLog.appendChild(notice);}}
    if(data.mastered?.length||data.deferred||data.saved?.length){{loadPracticeStats();if(studyLanguage.value===language)loadStudyList();}}
  }}catch(error){{pending.className='chat-message error';pending.textContent=error.message||'The chat request failed.';}}
  finally{{send.disabled=false;practiceQuestion.focus();practiceLog.scrollTop=practiceLog.scrollHeight;}}
}});
const uploadForm=document.getElementById('upload-form');const uploadStatus=document.getElementById('upload-status');
uploadForm.addEventListener('submit',async(event)=>{{event.preventDefault();
  const file=document.getElementById('upload-file').files[0];if(!file)return;
  if(file.size>{MAX_PDF_UPLOAD_BYTES}){{uploadStatus.textContent='That PDF is larger than the {MAX_PDF_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.';return;}}
  const params=new URLSearchParams({{filename:file.name,language:document.getElementById('upload-language').value,
    title:document.getElementById('upload-title').value.trim(),author:document.getElementById('upload-author').value.trim()}});
  const button=uploadForm.querySelector('button[type="submit"]');button.disabled=true;
  uploadStatus.textContent='Uploading and converting… a long book can take a minute or two.';
  try{{const response=await fetch('/upload-pdf?'+params,{{method:'POST',headers:{{'Content-Type':'application/pdf'}},body:file}});
    let data={{}};try{{data=await response.json();}}catch{{}}
    if(!response.ok)throw new Error(data.error||'The PDF could not be converted.');
    window.location.assign('/');
  }}catch(error){{uploadStatus.textContent=error.message||'The PDF could not be converted.';button.disabled=false;}}
}});
const studyLanguage=document.getElementById('study-language');const studyItemsList=document.getElementById('study-items');
const studyStatus=document.getElementById('study-status');const studyFilter=document.getElementById('study-filter');const studyType=document.getElementById('study-type');
const studyTabs={{active:document.getElementById('study-tab-active'),learned:document.getElementById('study-tab-learned')}};
let studyData={{active:[],learned:[]}};let studyView='active';
const requestedStudyLanguage=new URLSearchParams(window.location.search).get('study');
if(requestedStudyLanguage&&[...studyLanguage.options].some(option=>option.value===requestedStudyLanguage))studyLanguage.value=requestedStudyLanguage;
else studyLanguage.value=document.getElementById('practice-language').value;
function formatDate(value){{if(!value)return '';const date=new Date(value);return isNaN(date)?'':date.toLocaleDateString(undefined,{{year:'numeric',month:'short',day:'numeric'}});}}
function addElement(parent,tag,text,className){{const element=document.createElement(tag);if(text!==undefined)element.textContent=text;if(className)element.className=className;parent.appendChild(element);return element;}}
function renderStudyItems(){{
  for(const [view,button] of Object.entries(studyTabs)){{const selected=view===studyView;button.setAttribute('aria-pressed',String(selected));button.classList.toggle('quiet',!selected);
    button.textContent=(view==='active'?'Studying':'Learned')+' ('+studyData[view].length+')';}}
  const needle=studyFilter.value.trim().toLocaleLowerCase();const type=studyType.value;
  const items=studyData[studyView].filter(item=>(!type||item.concept_type===type)&&(!needle||[item.concept,item.written_form,...item.questions.flatMap(q=>[q.question,q.meaning])]
    .some(text=>(text||'').toLocaleLowerCase().includes(needle))));
  studyItemsList.replaceChildren();
  if(!studyData[studyView].length){{studyStatus.textContent=studyView==='active'?'Nothing to study yet in '+studyLanguage.value+'. Ask about a word while reading to add one.':'No learned items in '+studyLanguage.value+' yet.';return;}}
  studyStatus.textContent=items.length===studyData[studyView].length?'':items.length+' of '+studyData[studyView].length+' shown';
  items.forEach((item)=>{{const row=addElement(studyItemsList,'li');const details=addElement(row,'details');const summary=addElement(details,'summary');
    addElement(summary,'span',item.concept,'study-name');
    const meta=[item.concept_type==='vocabulary'?'Word':'Grammar concept'];
    if(item.part_of_speech&&item.part_of_speech!=='unknown')meta.push(item.part_of_speech);
    if(item.meanings&&item.meanings.length)meta.push(item.meanings[0]);
    if(item.written_form&&item.written_form.toLocaleLowerCase()!==item.concept.toLocaleLowerCase())meta.push('first saved as: '+item.written_form);
    addElement(summary,'span',meta.join(' · '),'study-meta');
    if(studyView==='learned')addElement(summary,'span','Learned '+formatDate(item.learned_at),'study-badge');
    const body=addElement(details,'div',undefined,'study-body');
    if(studyView==='learned'&&item.mastery_evidence){{addElement(body,'h3','Shown with');addElement(body,'p',item.mastery_evidence,'study-evidence');}}
    if(item.questions.length){{addElement(body,'h3',item.questions.length===1?'Question':'Questions ('+item.questions.length+')');const list=addElement(body,'ul');
      for(const question of item.questions){{const entry=addElement(list,'li',question.question+' ');addElement(entry,'time',formatDate(question.asked_at));
        if(question.meaning)addElement(entry,'div','Meaning: '+question.meaning,'study-meta');}}}}
    const dates=['Saved '+formatDate(item.created_at)];if(item.last_reviewed_at)dates.push('last practiced '+formatDate(item.last_reviewed_at));
    addElement(body,'h3','History');addElement(body,'time',dates.join(' · '));
  }});
}}
async function loadStudyList(){{studyStatus.textContent='Loading your study list…';
  try{{const response=await fetch('/study-items?language='+encodeURIComponent(studyLanguage.value));const data=await response.json();
    if(!response.ok)throw new Error(data.error||'Could not load the study list.');studyData=data;renderStudyItems();
  }}catch(error){{studyItemsList.replaceChildren();studyStatus.textContent=error.message||'Could not load the study list.';}}
}}
for(const [view,button] of Object.entries(studyTabs))button.addEventListener('click',()=>{{studyView=view;renderStudyItems();}});
studyFilter.addEventListener('input',renderStudyItems);studyType.addEventListener('change',renderStudyItems);
studyLanguage.addEventListener('change',loadStudyList);loadStudyList();
let selectedLanguage='';let catalogPage=1;
searchResults.addEventListener('submit',async(event)=>{{const form=event.target.closest('form[action="/open-gutenberg"]');if(!form)return;
  event.preventDefault();
  const button=form.querySelector('button[type="submit"]');if(button){{button.disabled=true;button.dataset.previousText=button.textContent;button.textContent='Opening…';}}
  searchStatus.textContent='Downloading, converting, and opening this book…';
  try{{const response=await fetch('/open-gutenberg',{{method:'POST',body:new URLSearchParams(new FormData(form))}});
    if(!response.ok){{let message='The book could not be opened.';try{{const data=await response.json();message=data.error||message;}}catch{{}}
      searchStatus.textContent=message;if(button){{button.disabled=false;button.textContent=button.dataset.previousText;}}return;}}
    window.location.assign('/');
  }}catch(error){{searchStatus.textContent=error.message||'The book could not be opened.';if(button){{button.disabled=false;button.textContent=button.dataset.previousText;}}}}
}});
// Each load bumps catalogRequest so a slow, older response (e.g. from an
// earlier keystroke) never overwrites the results of a newer one.
const searchInput=document.getElementById('gutenberg-search');let catalogRequest=0;
async function loadCatalogPage(){{const searchText=searchInput?.value.trim()||'';const request=++catalogRequest;
  searchResults.replaceChildren();
  if(!selectedLanguage&&!searchText){{searchStatus.textContent='';return;}}
  searchStatus.textContent='Loading books from the local catalog…';
  const selectedSort=document.getElementById('gutenberg-sort')?.value||'title';
  try{{const response=await fetch('/gutenberg-books?'+new URLSearchParams({{language:selectedLanguage,q:searchText,page:catalogPage,sort:selectedSort}}));
    const data=await response.json();if(request!==catalogRequest)return;if(!response.ok)throw new Error(data.error||'Could not read the local catalog.');
    const scope=searchText?(data.count===1?' book':' books')+' matching “'+searchText+'”'+(selectedLanguage?' in this language':''):' books in this language';
    searchStatus.textContent=data.count.toLocaleString()+scope+(data.count>data.books.length?' · showing the first '+data.books.length+(searchText?'; refine your search to narrow it down':''):'')+(selectedSort==='popular'&&!data.has_popularity?' · download popularity data to rank by recent downloads':'');
    for(const book of data.books){{const form=document.createElement('form');form.method='post';form.action='/open-gutenberg';
      const id=document.createElement('input');id.type='hidden';id.name='book_id';id.value=String(book.id);form.appendChild(id);
      const button=document.createElement('button');button.type='submit';button.className='result';
      const title=document.createElement('span');title.textContent=book.title;button.appendChild(title);
      const details=document.createElement('small');let authorText=(book.authors||[]).join('; ')||'Author unknown';
      // Searching every language: say which language each result is in.
      if(!selectedLanguage&&book.language_names?.length)authorText+=' · '+book.language_names.join(', ');
      details.textContent=book.downloads_30_days===null||book.downloads_30_days===undefined?authorText:authorText+' · '+Number(book.downloads_30_days).toLocaleString()+' downloads in last 30 days';
      button.appendChild(details);form.appendChild(button);searchResults.appendChild(form);}}
  }}catch(error){{if(request===catalogRequest)searchStatus.textContent=error.message||'Could not read the local catalog.';}}
}}
// Search as the learner types, waiting for a 300 ms pause between keystrokes.
let searchTimer;searchInput?.addEventListener('input',()=>{{clearTimeout(searchTimer);searchTimer=setTimeout(()=>{{catalogPage=1;loadCatalogPage();}},300);}});
if(languageSelect)languageSelect.addEventListener('change',()=>{{selectedLanguage=languageSelect.value;catalogPage=1;loadCatalogPage();}});
document.getElementById('gutenberg-sort')?.addEventListener('change',()=>{{catalogPage=1;loadCatalogPage();}});
document.getElementById('refresh-catalog').addEventListener('click',async(event)=>{{const button=event.currentTarget;button.disabled=true;
  searchStatus.textContent='Downloading and preparing the Project Gutenberg catalog…';
  try{{const response=await fetch('/refresh-gutenberg-catalog',{{method:'POST'}});const data=await response.json();
    if(!response.ok)throw new Error(data.error||'Catalog download failed.');window.location.reload();
  }}catch(error){{searchStatus.textContent=error.message||'Catalog download failed.';button.disabled=false;}}
}});
document.getElementById('refresh-popularity')?.addEventListener('click',async(event)=>{{const button=event.currentTarget;button.disabled=true;
  searchStatus.textContent='Downloading and indexing Gutenberg download statistics; this can take several minutes…';
  try{{const response=await fetch('/refresh-gutenberg-popularity',{{method:'POST'}});const data=await response.json();
    if(!response.ok)throw new Error(data.error||'Popularity update failed.');window.location.reload();
  }}catch(error){{searchStatus.textContent=error.message||'Popularity update failed.';button.disabled=false;}}
}});
</script>{THEME_SCRIPT}</body></html>"""

    # ---- Book page ----
    metadata = reader.metadata or {}
    title = str(metadata.get("title") or reader.jsonl_path.stem)
    author = str(metadata.get("author") or "")
    if batch:
        # SentenceReader never returns a batch that spans a chapter change,
        # so the first sentence's chapter labels the whole page.
        chapter = escape(str(batch[0].get("chapter") or "Unlabeled"))
        # Each sentence is its own <p>, which lets the page script make
        # sentences individually clickable to select one for the chat.
        paragraphs = "".join(f'<p>{escape(str(item.get("text", "")))}</p>' for item in batch)
        # sentence_index values come from the converter and appear in the
        # page footer ("folio") and status line; "?" if a record lacks one.
        first = batch[0].get("sentence_index", "?")
        last = batch[-1].get("sentence_index", "?")
        folio = f'{first}–{last}'
        status = f'Sentences {first}–{last} of {len(reader.sentences)}'
    else:
        chapter = ""
        paragraphs = '<p>You have reached the end of this book.</p>'
        folio = "End"
        status = f'{len(reader.sentences)} sentences read'
    # Disable "Next page" when nothing is shown or the book has been read to
    # the end (the current page is the last one).
    disabled = " disabled" if not batch or reader.finished else ""
    bookline = " · ".join(item for item in (author, str(metadata.get("language") or "")) if item)
    # Practice-language name for the book (e.g. "es" -> "Spanish"), used to
    # open the study list pre-filtered to that language; None if unsupported.
    study_language = study_language_for_book(metadata.get("language"))
    # Slider position for the current page size: inverse of the server's
    # k = 11 - zoom, clamped to the slider's 1-10 range.
    zoom_level = max(1, min(10, 11 - requested_k))
    # Table of contents: (chapter name, index of its first sentence) for each
    # run of consecutive sentences sharing a chapter label. A label that
    # reappears later in the book gets a second entry.
    chapters: list[tuple[str, int]] = []
    for index, sentence in enumerate(reader.sentences):
        name = str(sentence.get("chapter") or "Unlabeled")
        if not chapters or chapters[-1][0] != name:
            chapters.append((name, index))
    # Each chapter entry is a tiny form that POSTs to /seek with the chapter's
    # start position and the current page size.
    toc = ''.join(
        f'<form method="post" action="/seek"><input type="hidden" name="position" value="{index}">'
        f'<input type="hidden" name="k" value="{requested_k}"><button type="submit">{escape(name)}</button></form>'
        for name, index in chapters
    )
    # The book page template. Notable substitutions: the position slider
    # (0..len(sentences), shown 1-based as "{start + 1} / N", submitting to
    # /seek on change); the "Next page" form with hidden k, whose zoom slider
    # switches the form action to /resize; a "Study list" link carrying the
    # book's study language as ?study=...; and the chat sidebar. The script
    # at the end live-updates the text size and sentence count while the zoom
    # slider moves, before the form is submitted.
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)} · Ebook</title>
<style>{STYLE}</style>{THEME_HEAD}</head><body><header class="toolbar"><nav class="toolbar-links"><a class="brand" href="/library">Library</a>
<a class="brand" href="/library{f'?study={quote(study_language)}' if study_language else ''}#study-list">Study list</a></nav>
<div class="toolbar-end"><div class="bookline">{escape(title)}{f' · {escape(bookline)}' if bookline else ''}</div>{THEME_PICKER}</div></header>
<main class="desk"><button class="sidebar-toggle" id="chat-toggle" type="button" aria-expanded="false" aria-controls="chat-sidebar">Ask about this book</button>
<div class="reader-layout" id="reader-layout"><button class="quiet toc-toggle" id="toc-toggle" type="button" aria-expanded="false" aria-controls="toc">Show chapters</button>
<aside class="toc" id="toc" aria-label="Table of contents" hidden><h2>Contents</h2>{toc}</aside>
<div class="book-column"><form class="book-position" method="post" action="/seek">
<label for="position">Book position</label><input id="position" name="position" type="range" min="0" max="{len(reader.sentences)}" value="{start}"
 aria-label="Navigate through book" onchange="this.form.requestSubmit()"><span>{start + 1} / {len(reader.sentences)}</span>
<input type="hidden" name="k" value="{requested_k}"></form><article class="bookpage"><div class="running-title">{escape(title)}</div>
<div class="chapter">{chapter}</div><section class="reading">{paragraphs}</section>
<footer class="folio">{folio}</footer></article>
<form class="controls" method="post" action="/next">
<input id="k" name="k" type="hidden" value="{requested_k}">
<button type="submit"{disabled}>Next page&nbsp; →</button>
<label for="zoom">Zoom</label><input id="zoom" name="zoom" type="range" min="1" max="10" value="{zoom_level}"
 aria-label="Text size and sentences per page" onchange="this.form.action='/resize';this.form.requestSubmit()">
<span id="count-label">{requested_k} sentences per page</span>
<button class="quiet" type="submit" formaction="/reset">Start over</button>
<div class="status">{status}</div></form></div>
<aside class="chat-sidebar" id="chat-sidebar" aria-label="Book chat" hidden>
 <div class="chat-header"><h2>Ask about this book</h2><button class="quiet" id="chat-close" type="button" aria-label="Close chat">Close</button></div>
 <div class="chat-context" id="chat-context" aria-live="polite"></div>
 <div class="chat-log" id="chat-log" aria-live="polite"><div class="chat-message agent">Ask a question about the selected sentence, or ask a general question about the book.</div></div>
 <form class="chat-form" id="chat-form"><textarea id="chat-question" aria-label="Your question" placeholder="Type a question…" required></textarea>
 <button type="submit">Send</button></form>
</aside></div></main>
<script>
const zoom=document.getElementById('zoom');
const count=document.getElementById('k');
const countLabel=document.getElementById('count-label');
const toc=document.getElementById('toc');
const tocToggle=document.getElementById('toc-toggle');
tocToggle.addEventListener('click',()=>{{const isOpen=!toc.hidden; toc.hidden=isOpen;
  tocToggle.setAttribute('aria-expanded',String(!isOpen)); tocToggle.textContent=isOpen?'Show chapters':'Hide chapters';}});
const layout=document.getElementById('reader-layout');
const chat=document.getElementById('chat-sidebar');
const chatToggle=document.getElementById('chat-toggle');
const chatClose=document.getElementById('chat-close');
const chatContext=document.getElementById('chat-context');
const chatLog=document.getElementById('chat-log');
const chatForm=document.getElementById('chat-form');
const chatQuestion=document.getElementById('chat-question');
const chatSend=chatForm.querySelector('button[type="submit"]');
let chatHistory=[];
chatQuestion.addEventListener('keydown',(event)=>{{
  if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){{event.preventDefault();chatForm.requestSubmit();}}
}});
function resetChat(){{chatHistory=[]; chatLog.replaceChildren();
  const welcome=document.createElement('div'); welcome.className='chat-message agent';
  welcome.textContent='Ask a question about the selected sentence, or ask a general question about the book.';
  chatLog.appendChild(welcome);}}
function setChatOpen(open){{chat.hidden=!open; layout.classList.toggle('chat-open',open);
  chatToggle.setAttribute('aria-expanded',String(open)); if(open)chatQuestion.focus();}}
chatToggle.addEventListener('click',()=>setChatOpen(chat.hidden));
chatClose.addEventListener('click',()=>setChatOpen(false));
document.querySelectorAll('.reading p').forEach((sentence)=>sentence.addEventListener('click',()=>{{
  document.querySelectorAll('.reading p.selected-sentence').forEach((item)=>item.classList.remove('selected-sentence'));
  sentence.classList.add('selected-sentence'); chatContext.textContent=sentence.textContent.trim(); resetChat(); setChatOpen(true);
}}));
function addNotice(text){{const notice=document.createElement('div'); notice.className='chat-message notice';
  notice.textContent=text; chatLog.appendChild(notice);}}
function savedText(item){{return (item.reactivated?'Back in your study list: ':'Saved to your study list: ')+item.concept+
  (item.concept_type==='grammar'?' (grammar)':item.meaning?' ('+item.meaning+')':'');}}
function closeClarifications(){{chatLog.querySelectorAll('.clarify-options button').forEach((button)=>button.disabled=true);}}
function showClarification(clarification){{
  const box=document.createElement('div'); box.className='chat-message clarify';
  const prompt=document.createElement('div'); prompt.textContent=clarification.question;
  const row=document.createElement('div'); row.className='clarify-options';
  clarification.options.forEach((label,index)=>{{const button=document.createElement('button'); button.type='button'; button.textContent=label;
    button.addEventListener('click',async()=>{{closeClarifications(); button.classList.add('chosen');
      try{{const response=await fetch('/clarify',{{method:'POST',headers:{{'Content-Type':'application/json'}},
          body:JSON.stringify({{id:clarification.id,option:index+1}})}});
        const data=await response.json(); if(!response.ok)throw new Error(data.error||'Could not save your answer.');
        chatHistory.push({{role:'user',content:'(Answered your question: '+label+')'}});
        for(const item of data.saved)addNotice(savedText(item));
      }}catch(error){{addNotice(error.message||'Could not save your answer.');}}
      chatLog.scrollTop=chatLog.scrollHeight;}});
    row.appendChild(button);}});
  box.append(prompt,row); chatLog.appendChild(box);}}
chatForm.addEventListener('submit',async(event)=>{{event.preventDefault(); const question=chatQuestion.value.trim(); if(!question)return;
  closeClarifications();
  const bubble=document.createElement('div'); bubble.className='chat-message user'; bubble.textContent=question; chatLog.appendChild(bubble);
  chatQuestion.value=''; chatQuestion.disabled=true; chatSend.disabled=true; chatSend.textContent='…';
  const pending=document.createElement('div'); pending.className='chat-message agent'; pending.textContent='Thinking…'; chatLog.appendChild(pending);
  chatLog.scrollTop=chatLog.scrollHeight;
  try{{
    const response=await fetch('/chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{
      question, selected_sentence:chatContext.textContent.trim(), history:chatHistory
    }})}});
    const data=await response.json(); pending.remove();
    if(!response.ok)throw new Error(data.error||'The chat request failed.');
    if(data.earlier_clarification){{for(const item of data.earlier_clarification.saved)addNotice(savedText(item));}}
    const answer=document.createElement('div'); answer.className='chat-message agent'; answer.textContent=data.answer; chatLog.appendChild(answer);
    chatHistory.push({{role:'user',content:question}},{{role:'assistant',
      content:data.answer+(data.clarification?'\\n\\n'+data.clarification.question:'')}});
    for(const item of data.saved||[])addNotice(savedText(item));
    if(data.clarification)showClarification(data.clarification);
  }}catch(error){{pending.className='chat-message error'; pending.textContent=error.message||'The chat request failed.';}}
  finally{{chatQuestion.disabled=false; chatSend.disabled=false; chatSend.textContent='Send'; chatQuestion.focus(); chatLog.scrollTop=chatLog.scrollHeight;}}
}});
function applyZoom(){{const level=Number(zoom.value); const amount=11-level;
  count.value=amount; countLabel.textContent=amount+' sentence'+(amount===1?'':'s')+' per page';
  document.documentElement.style.setProperty('--reader-size',(16+level*2.6)+'px');}}
zoom.addEventListener('input',applyZoom); applyZoom();
</script>{THEME_SCRIPT}</body></html>"""
