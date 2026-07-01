# Redrob Intelligent Candidate Discovery & Ranking
## Team Shankaracharya | POC: Sana Venkata Brahmaiah

---

## Overview

This system ranks 100,000 candidates for a Senior AI Engineer role at Redrob AI. It surfaces the top 100 who genuinely fit — using semantic understanding, behavioral signals, and deep profile analysis rather than keyword matching.

Built around one core principle from the JD: **"10 great matches > 1000 maybes."**

---

## Pipeline Architecture

The full pipeline is two steps:

```
Step 1 — precompute_v2.py   (run once, GPU recommended)
Step 2 — rank_v2_latest.py         (CPU only, < 5 minutes)
```

### Why two steps?

`precompute_v2.py` generates BGE-M3 embeddings for all 100K candidates and the JD — this is compute-heavy (~21 min on A100) but runs only once. `rank_v2_latest.py` loads those precomputed artifacts and ranks in under 1 minute on CPU — well within the 5-minute constraint.

The pipeline produces `submission_shankaracharya.csv`, which is the spec-required format (see "Submission file format" below).

### Sandbox demo — `sandbox_1st_July.ipynb`

`sandbox_1st_July.ipynb` is a **single combined notebook** that runs the same logic as `precompute_v2.py` + `rank_v2_latest.py`, on a 50-candidate sample embedded directly in the notebook. No Drive, no uploads, no setup — just click **Runtime → Run all**.

It is split into two sections:

- **Section A — Setup / Precompute** (not timed): installs, loads the 50-candidate sample, builds metadata, generates BGE-M3 embeddings against the JD text.
- **Section B — Ranking Step** (timed): hard filters → scoring → reasoning → CSV → validation → download. Prints total ranking time against the spec's 5-minute budget.

Open in Colab and click **Runtime → Run all**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11XUbyGPGvbNyi7SNd2_d-eJXupbQ1glD)

---

## Repository Structure

| File | Purpose |
|------|---------|
| `precompute_v2.py` | Step 1 — generates BGE-M3 embeddings + metadata for all 100K candidates |
| `rank_v2_latest.py` | Step 2 — loads artifacts, applies hard filters + scoring, outputs top 100 CSV |
| `sandbox_1st_July.ipynb` | End-to-end demo on 50 embedded sample candidates — no setup needed |
| `redrob_India_runs_v2.ipynb` | Original Colab notebook used to run precompute_v2.py on A100 GPU |
| `rank_local_v2_latest.ipynb` | Local Jupyter notebook used to run the ranking step on laptop |
| `submission_shankaracharya.csv` | Final ranked output — top 100 candidates. **Spec-required format.** |
| `requirements.txt` | Python dependencies |
| `submission_metadata.yaml` | Submission metadata per hackathon spec |

---

## Submission file format — CSV vs XLSX discrepancy

The written submission spec is explicit in two places that the required format is `.csv`:
- Section 2: *"Filename: Your team's registered participant ID, with .csv extension."*
- Section 6 (common rejections): *"Submission file submitted as .xlsx or .json instead of .csv."*

However, the recruiter's portal clarification email states: *"Please submit the ranked output in Excel (.xlsx) format. The portal requirement is the correct one, so you do not need to submit a CSV file."*

**Our approach:** the pipeline (`rank_v2_latest.py` / `rank_local_v2_latest.ipynb`) produces `submission_shankaracharya.csv` — the spec-compliant canonical file, and the same format used by the sandbox demo. For portal upload, `submission_shankaracharya.xlsx` is produced by converting this CSV afterward (opening it in Excel and using "Save As") rather than being generated inside the ranking code itself — this keeps the ranking pipeline identical to the sandbox demo, with no divergence in logic or output format between the two.

---

## How to Run

### Step 1 — Precompute (run once, GPU recommended)

```bash
pip install FlagEmbedding faiss-cpu numpy pandas tqdm

python precompute_v2.py \
    --input candidates.jsonl \
    --out_dir ./artifacts_v2 \
    --batch_size 256
```

Outputs saved to `artifacts_v2/`:
- `embeddings.npy` — BGE-M3 embeddings for all 100K (~410MB)
- `metadata.pkl` — extracted signals and scoring metadata (~134MB)
- `jd_embedding.npy` — real JD embedding (4KB)

GPU timing: T4 ~2.5 hours | A100 batch_size=512 ~21 minutes

### Step 2 — Rank (< 5 minutes, CPU only)

```bash
python rank_v2_latest.py \
    --artifacts ./artifacts_v2 \
    --out ./submission_shankaracharya.csv \
    --top_n 100
```

Output: `submission_shankaracharya.csv` — 100 candidates with `candidate_id, rank, score, reasoning` (required format).

For portal upload as `.xlsx` (see "Submission file format" above), convert the CSV afterward — not part of the timed ranking step. Simplest option: open `submission_shankaracharya.csv` in Excel and use **File → Save As → .xlsx**. (Note: a `pandas.to_excel()` one-liner would also work but pulls in `openpyxl` as a dependency anyway, so it doesn't actually avoid installing it — the Excel GUI route avoids that entirely.)

### Local notebook run (`rank_local_v2_latest.ipynb`)

Used for interactive local development — includes an `inspect(rank_position)` helper for manually reviewing why any specific candidate landed where it did. Produces `submission_shankaracharya.csv` into `outputs_v2/`, same as the CLI script.

### Sandbox demo (no setup needed)

Open in Colab and click **Runtime → Run all**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11XUbyGPGvbNyi7SNd2_d-eJXupbQ1glD)

### Video Demo

[Watch on YouTube](https://youtu.be/uQQ-9zBLMlQ) — a screencast showing the pipeline running end-to-end, from JD input through hard filtering and scoring to the final explainable ranked output.

---

## Architecture

```
candidates.jsonl (487MB)
        │
        ▼ precompute_v2.py (GPU, run once)
        │
        ├── Extract metadata: signals, career flags, avg_tenure,
        │   summary_quality, company_size, FAANG flag
        ├── Build text: FULL summary + FULL career descriptions + skills
        ├── Generate real BGE-M3 JD embedding → jd_embedding.npy
        └── BGE-M3 embeddings → embeddings.npy + metadata.pkl
                │
                ▼ rank_v2_latest.py (CPU, < 5 min)
                │
                ├── Stage 1: Hard filters → 1,126 survivors from 100K
                ├── Stage 2: Feature (40%) + Semantic (35%) + Behavioral (25%)
                │          × Penalty multipliers (stacked)
                └── Top 100 → submission_shankaracharya.csv with reasoning
```

**Key design decision:** `candidates.jsonl` is read exactly once during precompute. The ranking step only loads precomputed artifacts — making the <5 min constraint comfortably achievable.

---

## Approach

### Why not keyword matching?

The JD explicitly warns: *"The right answer is not to find candidates whose skills section contains the most AI keywords. That's a trap."*

We use **BAAI/BGE-M3** — a hybrid dense+sparse retrieval model that:
- Captures semantic meaning ("vector search" ≈ "dense retrieval")
- Handles rare technical keywords (NDCG, Qdrant, FAISS) that pure dense models miss
- Matches the JD's own requirement for hybrid search systems
- Embeds the actual JD text — not a proxy centroid (v2 improvement)

### Stage 1 — Hard Filters (1,126 survivors from 100K)

Rule-based rejection before any ML scoring:

- **Verification:** reject if both email AND phone unverified
- **Availability:** `open_to_work = false` or `notice_period > 60 days`
- **Location:** not willing to relocate AND not in preferred cities
- **Career:** entire career at consulting firms, pure research, CV/speech without NLP
- **Integrity:** experience sum mismatch > 6 months, any skill with zero duration

### Stage 2 — Scoring

**Feature score (40%):** 12 rule-based signals including title relevance, experience range, location fit, avg tenure (title-chaser detection), company size (growth-stage preferred), redrob skill assessments.

**Semantic score (35%):** BGE-M3 embeddings + keyword matching with two multipliers:
- *Shipper multiplier:* rewards candidates who combine ML depth with rapid shipping culture
- *Pre-LLM multiplier:* no penalty for LangChain users who have classical IR roots

**Behavioral score (25%):** Redrob platform signals weighted toward reachability — recruiter response rate (35%), last active date (25%), interview completion, GitHub, LinkedIn.

---

## Known Caveats & Assumptions

These are places where the JD is silent or ambiguous, and we made an explicit design choice rather than a literal JD requirement. Flagging them here so evaluators (and recruiters, if they follow up on specific candidates) know these are soft signals, not hard rules derived from the JD text.

### Visa sponsorship (outside-India candidates)

The JD says location is *"case-by-case"* for candidates outside India and that Redrob *"doesn't sponsor work visas."* On recruiter clarification: this is not a blanket refusal to consider such candidates — practically, it is the **candidate's own responsibility to arrange their own visa/work authorization**, and this should be communicated directly by the recruiter to any outside-India candidate who surfaces, rather than something our ranking system should silently hard-reject on their behalf.

Accordingly, `location_bucket == 'outside_india'` is treated as a **soft penalty (×0.50)**, not a hard filter — such candidates remain eligible to appear in the ranked output if their other signals are strong enough, rather than being excluded outright. In our current 100K master list, 24,887 candidates (~24.9%) are outside India; in the actual top-100 run, zero of them scored highly enough to make the cut, so this caveat did not change the final output — but it could in a future run with a different score distribution.

### Salary (`salary_max > 60 LPA` penalty)

The JD **does not mention compensation or salary figures anywhere**. The `×0.90` penalty applied to candidates with `expected_salary_range_inr_lpa.max > 60` is a team-added assumption, not a JD-derived requirement.

Two data points make this penalty worth reconsidering:

- **Market context:** current (2026) senior AI engineer pay in India at product companies runs ₹25–60 LPA generally, with GenAI/LLM/MLOps specialists — exactly the profile this JD wants — commonly reaching ₹35–70+ LPA, and remote roles for US firms equivalent to ₹60–80 LPA. ₹60 LPA is squarely inside the range a strong specialist could reasonably expect, not an outlier ask.
- **Dataset impact:** only 36 of 75,113 India candidates (0.048%) and 3 of 24,887 outside-India candidates (0.012%) exceed ₹60 LPA at all — so the penalty affects a negligible slice of the pool, but for the handful it does hit, it risks penalizing exactly the high-value specialists the JD is trying to attract. Recruiters should treat this as a note to double-check during outreach, not as disqualifying.

**Salary EDA — India vs. outside India in the dataset.** We ran a full scan of `expected_salary_range_inr_lpa` across all 100,000 candidates, split by country. Expected-max salary is nearly identical everywhere: India averages ₹19.9 LPA (median ₹19.5), and every non-India country clusters within noise of the same figure — USA ₹19.8, Singapore ₹19.7, UAE ₹19.7, Germany ₹19.6, Australia ₹19.6, UK ₹19.6, Canada ₹19.4 LPA. This does not match real-world compensation patterns: independent market research shows US AI engineers commonly earn $110K+ (roughly ₹90 LPA+ at current exchange rates), and cost-of-living-adjusted pay in the UK, Germany, Canada, etc. is also well above Indian averages. The fact that every country in this dataset reports essentially the same INR-denominated expected salary — rather than the large, well-documented gaps that exist in reality — indicates the `expected_salary_range_inr_lpa` field in this dataset is not meaningfully correlated with candidate country, and is likely populated independently of geography (i.e., synthetically, for this hackathon's dataset) rather than reflecting real compensation expectations. We're flagging this so the salary field is understood as a weak, possibly non-informative signal rather than a reliable indicator of a candidate's actual market value or location-based expectations — it should not be over-weighted in future scoring iterations.

---

## Key Data Findings

| Finding | Impact on design |
|---------|-----------------|
| Only 16K pass basic verification | Hard filters working correctly |
| Salary max: 74 LPA (pool-wide); only 0.048% (India) / 0.012% (outside India) exceed 60 LPA | >60 LPA penalty affects a negligible slice of the pool — see Known Caveats |
| Expected salary is statistically identical across all countries in the pool (mean ~₹19.6–19.9 LPA everywhere, India and abroad alike) | Suggests the salary field isn't meaningfully country-correlated in this dataset — treated as a weak signal accordingly |
| Exp mismatch cliff: 6mo → 130+mo | 6-month threshold is data-driven |
| Summary avg 877 chars, all >400 | v1 truncation at 200 chars lost signal; v2 uses full text |
| Full text avg 543 tokens, max 1,161 | No truncation needed — all fit within BGE-M3 2048 limit |
| 24,887 / 100,000 candidates (~24.9%) are outside India | Treated as soft penalty, not hard reject (see Known Caveats — visa sponsorship) |

### Honeypot Handling

Two profile integrity checks catch them naturally:
1. Experience sum mismatch > 6 months → 49 candidates
2. Any skill with `duration_months = 0` → 21 candidates

---

## Constraints Met

| Constraint | Status |
|------------|--------|
| Ranking step < 5 min | ✅ < 1 min on CPU |
| ≤ 16GB RAM during ranking | ✅ ~5GB peak |
| CPU only during ranking | ✅ No GPU in rank_v2_latest.py |
| No network during ranking | ✅ All local |
| ≤ 5GB intermediate state | ✅ 410MB + 134MB + 4KB |
| Exactly 100 candidates | ✅ Validated |
| Scores monotonically decreasing | ✅ Validated |
| No duplicate candidate IDs | ✅ Validated |

---

## Requirements

```
numpy>=1.24,<2.0
pandas>=2.0
FlagEmbedding>=1.2
torch>=2.0
transformers>=4.36
faiss-cpu>=1.7
tqdm>=4.65
```

---

## Submission History

| Version | Key changes | Status |
|---------|-------------|--------|
| v1 | Centroid JD proxy, 200-char summary | Submitted |
| v2 | Real JD embedding, full text, shipper/pre-LLM logic, FAANG penalty, Tier-1 city split | Current |

---

## Team

**Team Name:** Shankaracharya
**POC:** Sana Venkata Brahmaiah | brammaayyadsai@gmail.com
**Member:** Debosree Chatterjee | debosree.chatterjee123@gmail.com
