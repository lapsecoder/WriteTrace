# WriteTrace Frontend

The Astro 7 workspace uses TypeScript and Tailwind CSS 4. It keeps the
editorial design and uses local system fonts. Browser features work without
paid services or external document APIs.

## Document import

Choose **Import document** or drop one file on the form. Review the editable
text before choosing **Analyse text**. Replacing a nonempty draft requires
confirmation. Failed or stale imports leave the editor unchanged.

- Files are limited to 10 MB and extracted text to 30,000 Unicode code points.
- PDF.js reads selectable text on up to 100 pages. Image scans need OCR
  beforehand. Review multi-column order and line breaks. Unlock protected
  PDFs before importing.
- DOCX uses fflate to extract the main Word XML body (up to 8 MB of XML).
  Headers, footers, embedded objects and formatting are excluded.
- TXT, MD and Markdown preserve the original markup. Use UTF-8 or UTF-16 with
  a byte order mark. Line endings are normalized in the editor.

The PDF worker and parsers load from the same site on demand. Neither the
file nor its name is sent to the analysis service. The editor text is posted
to the configured backend only on submission. Optional local history keeps
up to ten summaries, with date, word count and result. Turning it off clears
them. The page does not save the draft to browser storage.

## Writing DNA

The browser updates the style panel as the draft changes. Select a sentence
bar or paragraph to locate it in the editor. Select a repeated word or
punctuation mark again to move to its next occurrence. Paging preserves
document order for rhythm and structure, and frequency order for counts.

Sentence lengths use English sentence segmentation. Variation is population
standard deviation in words. Vocabulary counts ignore case, and the repeated
word list excludes terms shorter than four characters. The unique ratio uses
all tokens. Each nonempty line with words is counted as a paragraph.
These descriptive statistics can differ from the model's tokenizer.

Document-level authorship estimates, confidence and signals come from
`POST /api/v1/analyze`. No paragraph authorship scores are shown. See
[the segment evaluation](experiments/phase5a-report.md) for the limitations.
The editor supports cancellation and a 30-second timeout.

## Comparing writing styles

Select **Compare writing** at the analysis desk. Enter the current draft in
the main editor. Paste a reference into the second editor or choose up to
five files with **Import samples**. The same format and file limits apply
to each reference. A failed batch leaves existing samples unchanged.
**Selected sample** shows draft minus reference for each measure.

**Personal baseline** compares the draft against the median and observed
range of three to five distinct samples. Use at least 50 words per document
and choose similar topics and genres. Each eligible sample counts once.
Duplicates are identified after normalizing Unicode, whitespace and case.
Copies of the draft are excluded. This comparison cannot verify authorship,
detect plagiarism or determine AI use.

The six measures cover mean sentence length, its population standard
deviation, average distinct word count in complete 50-word blocks, long
words and commas per 100 words, and sentences containing question marks
per 100 sentences. A dash indicates insufficient data. The dot represents
the draft and each tick a reference. Each row has its own scale.

Reference text and filenames stay in tab memory while switching views.
Removing the samples or reloading the page clears them. No reference data
is included in history, exports or inference requests. The existing
**Analyse text** action continues to submit only the main draft.
Comparison uses the browser's built-in text processing and adds no paid
services or dependencies.

## Local reports

After a successful analysis, choose **Download PDF** for a print-ready A4
report or **Save HTML** for the original expandable report. PDF generation
loads pdf-lib on demand from the same site. The browser creates the file
locally without another inference call or an external conversion service.

The PDF includes the UTC export date, model metadata, document-level
estimates, warnings, Writing DNA statistics and a sentence-length chart.
Longer texts are grouped into 36 consecutive bins. Signal bars show each
shift relative to the largest absolute shift in the result. A short text
gets an insufficient-evidence report without probabilities or signal rows.
The PDF excludes the draft, imported filename and repeated-word list.
Reports still contain analysis results, so share them with care.

Editing or clearing the draft invalidates the result, including any PDF
generation still in progress.

## Configuration

| Variable | Scope | Default | Meaning |
| -------- | ----- | ------- | ------- |
| `PUBLIC_WRITETRACE_API_BASE` | build-time (client-visible) | *(unset → same-origin)* | Backend **origin**. Endpoint paths are always the full `/api/v1/...`, so the default request is `/api/v1/analyze`. A trailing `/api` is accepted and normalised away, so `/api`, `""` and unset are equivalent. Set e.g. `http://127.0.0.1:8000` to call a backend on another origin. |
| `WRITETRACE_BACKEND_ORIGIN` | dev/preview server only | `http://127.0.0.1:8000` | Target the local `/api` proxy forwards to. |

### URL composition

One rule: **the endpoint path is always the full `/api/v1/...` path and
`PUBLIC_WRITETRACE_API_BASE` is the origin it is appended to.** A trailing
`/api` on the base is stripped, so the `/api` segment can never be duplicated
(this previously produced `/api/api/v1/...`, which 404s).

| `PUBLIC_WRITETRACE_API_BASE` | Resulting request |
| ---------------------------- | ----------------- |
| *(unset)*                    | `/api/v1/analyze` |
| `""`                         | `/api/v1/analyze` |
| `/api`                       | `/api/v1/analyze` |
| `http://127.0.0.1:8000`      | `http://127.0.0.1:8000/api/v1/analyze` |
| `http://127.0.0.1:8000/api`  | `http://127.0.0.1:8000/api/v1/analyze` |

Both supported deployments share these path semantics: the Astro dev/preview
proxy forwards `/api/v1/x` to the backend **without** stripping the prefix, and
a same-origin host routes `/api/v1/x` to the API alongside the static site.
No deployment URL is ever hardcoded in the client bundle.

No secret is required or exposed: the frontend is a static page and the backend
is local, unauthenticated and stateless.

### CORS and local development

The recommended local setup avoids CORS entirely by letting the dev/preview
server proxy same-origin `/api` requests to the local FastAPI server. This is
configured in `astro.config.mjs`. If you instead point the built frontend at an
absolute backend URL that differs from the page origin, the **backend** must
allow that origin — WriteTrace deliberately ships **no permissive CORS policy**,
so add the specific origin only if you need it (do not use `*`).

## Commands

```bash
# from the repository root
cd frontend
npm install

npm run dev        # dev server on :4321 (proxies /api -> :8000)
npm run build      # type-check (astro check) + production build into dist/
npm run preview    # serve dist/ with the same /api proxy
npm run typecheck  # tsc --noEmit
npm run check      # astro check
npm test           # vitest (59 tests)
```

Start the backend in a second terminal:

```bash
# repository root
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

## Architecture

```
frontend/
├─ astro.config.mjs           # static build, Tailwind plugin, dev/preview /api proxy
├─ vitest.config.ts           # jsdom unit tests
├─ public/favicon.svg         # inline SVG mark (no network)
├─ src/
│  ├─ layouts/BaseLayout.astro
│  ├─ pages/index.astro       # the workspace page (static shell + island)
│  ├─ components/             # Masthead, HealthNote, ProbabilityBar,
│  │                          # SignalList, ResultsPanel, Disclaimer
│  ├─ lib/
│  │  ├─ types.ts             # TypeScript mirrors of backend/schemas.py
│  │  ├─ api.ts               # fetch client; typed errors; no inference
│  │  ├─ validate.ts          # local validation mirroring the backend
│  │  ├─ format.ts            # presentation-only formatting helpers
│  │  ├─ render-result.ts     # isomorphic result renderer
│  │  └─ workspace.ts         # the analysis controller (the only client JS)
│  └─ styles/global.css       # paper design system (Tailwind + custom layer)
└─ tests/                     # vitest suites + real backend fixtures
```

`types.ts` is the single source of the client-side contract and is hand-synced
with `backend/schemas.py` / `docs/api.md`.

## Tests

`npm test` runs 59 unit tests covering: formatting (no fabricated values),
local validation, the API client (endpoint, payload, 422 / network / malformed
handling), the controller (counts, validation, verbatim submission, duplicate
submission prevention, text preservation on failure, re-analysis), and the
result renderer (normal / abstained / mixed states, null confidence, signal
rendering, XSS escaping, and that no segment verdicts appear).

Fixtures in `tests/fixtures/real-responses.json` were captured from the real
backend (`final-v1`) so the UI is tested against actual responses. Regenerate
with the backend running if the contract changes.

## Accessibility & responsiveness

- Semantic landmarks, a single `h1`, ordered headings, a skip link, associated
  labels, `aria-live` status regions and `role="status"`/`role="alert"` for async
  updates.
- Visible `:focus-visible` outlines in the accent color; full keyboard
  operation.
- All motion (entrance, stamp reveal, ink spread) is restrained and disabled
  under `prefers-reduced-motion`.
- Layout is fluid from mobile to desktop with no fixed pixel widths; the editor
  and results remain usable on narrow screens.

## Design notes

Warm off-white paper, ink-black serif headings, monospaced micro-labels,
graphite rules and a single muted red accent (used only for the "machine"
direction and annotations). Probability is shown as a labelled two-segment bar
with text values and an `aria-label`, so the information never depends on color
alone. Signals read as margin annotations, never as proof.