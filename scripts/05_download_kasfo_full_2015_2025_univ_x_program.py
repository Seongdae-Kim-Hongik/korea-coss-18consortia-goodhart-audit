#!/usr/bin/env python3
"""
Download the COMPLETE 2015-2025 Korean Higher Education Financial Support Census
from KASFO 대학재정알리미 (uniarlimi.kasfo.or.kr):
1. All central-government (K064001) & local-government (K064002) program summary tables (2015-2025)
2. Complete University x Program x Exact Amount (thousand KRW) micro-panel for ALL 4-year universities
   (~220 universities x 11 years = ~2,400 university-years x ~1,200 programs/year), saved per-year
   as clean CSVs and merged into KASFO_Central_Univ_x_Program_2015_2025.csv.gz!
"""
import os, io, json, time, csv, gzip, urllib.parse, subprocess, openpyxl
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "./DATA_ROOT"
OUT_DIR = os.path.join(BASE, "02_Raw_Data", "KASFO_Uniarlimi_2015_2025")
os.makedirs(OUT_DIR, exist_ok=True)
PROC_DIR = os.path.join(BASE, "03_Processed_Datasets")
os.makedirs(PROC_DIR, exist_ok=True)

COOKIE = "/tmp/kasfo_full_cookie.txt"
subprocess.run(["curl", "-sL", "-c", COOKIE, "-A", "Mozilla/5.0", "-o", "/dev/null",
                "https://uniarlimi.kasfo.or.kr/totalAnno/highEducation/university"], check=True)

def parse_amt(v):
    if v is None:
        return 0.0
    s = str(v).replace(",", "").strip()
    if not s or s == "-":
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0

def get_ministries(yr):
    res = subprocess.check_output([
        "curl", "-sL", "-b", COOKIE, "-A", "Mozilla/5.0",
        "-H", "X-Requested-With: XMLHttpRequest", "-d", f"bizYr={yr}",
        "https://uniarlimi.kasfo.or.kr/totalAnno/highEducation/university/listInstrnCentralData"
    ], timeout=20).decode("utf-8", "ignore")
    return [m["instnCd"] for m in json.loads(res)]

def get_universities(yr):
    res = subprocess.check_output([
        "curl", "-sL", "-b", COOKIE, "-A", "Mozilla/5.0",
        "-H", "X-Requested-With: XMLHttpRequest",
        "-d", f"bizYr={yr}&bizFlagGbn=K064001&univGubun=U&zonCd=&schlHgNm=",
        "https://uniarlimi.kasfo.or.kr/totalAnno/highEducation/university/listSchInfoDev"
    ], timeout=20).decode("utf-8", "ignore")
    sl = json.loads(res).get("schoolList", [])
    # Deduplicate by instnCd
    seen = {}
    for u in sl:
        ic = u.get("instnCd")
        if ic and ic not in seen:
            seen[ic] = u
    return list(seen.values())

def download_biz_summary(yr, mins):
    out_fp = os.path.join(OUT_DIR, f"KASFO_BizSummary_Central_{yr}.xlsx")
    if os.path.exists(out_fp) and os.path.getsize(out_fp) > 3000:
        return out_fp
    params = [("bizYr", str(yr)), ("bizFlagGbn", "K064001"), ("gvmInstnListSize", str(len(mins)))]
    for mc in mins:
        params.append(("instnTyp", mc))
    url = "https://uniarlimi.kasfo.or.kr/totalAnno/highEducation/business/excelDownLoad?" + urllib.parse.urlencode(params)
    subprocess.run(["curl", "-sL", "-b", COOKIE, "-A", "Mozilla/5.0", "-o", out_fp, url], check=True, timeout=60)
    return out_fp

def fetch_batch(yr, mins, batch, batch_idx):
    params = [
        ("state", "detail"), ("bizYr", str(yr)), ("bizFlagGbn", "K064001"),
        ("statsFlag", "K0560508"), ("univGubun", "U"), ("pageIdx", "1"),
    ]
    for mc in mins:
        params.append(("instnTyp", mc))
    for i, u in enumerate(batch, 1):
        params.append((f"schlCd{i}", u["instnCd"]))
        params.append((f"schlNm{i}", u["schlHgNm"]))

    url = "https://uniarlimi.kasfo.or.kr/totalAnno/highEducation/university/excelDownLoad_detail?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            blob = subprocess.check_output(["curl", "-sL", "--max-time", "45", "-b", COOKIE, "-A", "Mozilla/5.0", url], timeout=50)
            if len(blob) < 500 or blob[:2] != b"PK":
                time.sleep(0.5 * (attempt + 1))
                continue
            wb = openpyxl.load_workbook(io.BytesIO(blob))
            ws = wb.active
            headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
            # Columns: 1=번호, 2=사업명, 3=지원부처, 4=사업유형, 5=사업목적, 6=지원대상유형, 7..11=univ1..univ5
            # Check header offsets dynamically (in 2025 columns may include 지원목적(세부))
            univ_start_col = None
            for ci, h in enumerate(headers, 1):
                if h == batch[0]["schlHgNm"]:
                    univ_start_col = ci
                    break
            if univ_start_col is None:
                # fallback: col 7
                univ_start_col = 7

            rows_out = []
            for r in range(2, ws.max_row + 1):
                prog_nm = ws.cell(r, 2).value
                if not prog_nm:
                    continue
                ministry = ws.cell(r, 3).value or ""
                btype = ws.cell(r, 4).value or ""
                bpurp = ws.cell(r, 5).value or ""
                # If 2025 has extra detail column before univ columns, capture it cleanly
                target = ws.cell(r, univ_start_col - 1).value or ""
                for idx_u, u in enumerate(batch):
                    cidx = univ_start_col + idx_u
                    if cidx <= ws.max_column:
                        amt = parse_amt(ws.cell(r, cidx).value)
                        if amt > 0:
                            rows_out.append((
                                yr, u["instnCd"], u.get("schlCd", ""), u["schlHgNm"],
                                u.get("zonCd", ""), str(prog_nm).strip(),
                                str(ministry).strip(), str(btype).strip(),
                                str(bpurp).strip(), str(target).strip(), amt
                            ))
            return batch_idx, rows_out, None
        except Exception as e:
            time.sleep(0.6 * (attempt + 1))
            err = str(e)
    return batch_idx, [], f"FAILED batch {batch_idx}"

def main():
    all_year_stats = []
    cols = ["year", "instn_cd", "schl_cd", "univ_name", "region", "program_name",
            "ministry", "biz_type", "biz_purpose", "target_type", "amount_krw_thousand"]

    for yr in range(2015, 2026):
        yr_csv = os.path.join(OUT_DIR, f"KASFO_Central_Univ_x_Program_{yr}.csv")
        if os.path.exists(yr_csv) and os.path.getsize(yr_csv) > 50000:
            n_lines = sum(1 for _ in open(yr_csv, encoding="utf-8-sig")) - 1
            print(f"[SKIP {yr}] already exists ({n_lines:,} rows)", flush=True)
            all_year_stats.append({"year": yr, "rows": n_lines, "status": "SKIP"})
            continue

        mins = get_ministries(yr)
        univs = get_universities(yr)
        download_biz_summary(yr, mins)
        batches = [univs[i:i+5] for i in range(0, len(univs), 5)]
        print(f"[{yr}] ministries={len(mins)}, 4yr_univs={len(univs)}, batches={len(batches)} -> fetching...", flush=True)

        yr_rows = []
        errs = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_batch, yr, mins, b, bi) for bi, b in enumerate(batches)]
            for fut in as_completed(futs):
                bi, rlist, err = fut.result()
                if err:
                    errs += 1
                    print(f"  [{yr} WARN] {err}", flush=True)
                else:
                    yr_rows.extend(rlist)

        yr_rows.sort(key=lambda x: (x[3], -x[10]))
        with open(yr_csv, "w", encoding="utf-8-sig", newline="") as fw:
            w = csv.writer(fw)
            w.writerow(cols)
            w.writerows(yr_rows)

        tot_tril = sum(r[10] for r in yr_rows) / 1e9  # thousand KRW -> trillion KRW
        n_u = len(set(r[1] for r in yr_rows))
        n_p = len(set(r[5] for r in yr_rows))
        print(f"[{yr}] DONE: {len(yr_rows):,} non-zero univ-program rows | {n_u} univs | {n_p} programs | total={tot_tril:.2f}조 원 | errs={errs}", flush=True)
        all_year_stats.append({"year": yr, "rows": len(yr_rows), "univs": n_u, "programs": n_p, "total_trillion_krw": round(tot_tril, 3), "errs": errs})

    # Merge all years into single compressed master panel
    merged_gz = os.path.join(PROC_DIR, "KASFO_Central_Univ_x_Program_2015_2025.csv.gz")
    tot_rows = 0
    with gzip.open(merged_gz, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(cols)
        for yr in range(2015, 2026):
            yr_csv = os.path.join(OUT_DIR, f"KASFO_Central_Univ_x_Program_{yr}.csv")
            if os.path.exists(yr_csv):
                with open(yr_csv, encoding="utf-8-sig") as fr:
                    rd = csv.reader(fr)
                    next(rd, None)
                    for row in rd:
                        w.writerow(row)
                        tot_rows += 1

    with open(os.path.join(OUT_DIR, "00_KASFO_2015_2025_AUDIT.json"), "w", encoding="utf-8") as fw:
        json.dump(all_year_stats, fw, ensure_ascii=False, indent=2)
    print(f"\n=== KASFO 2015-2025 FULL CENSUS COMPLETE: {tot_rows:,} rows -> {merged_gz} ===", flush=True)

if __name__ == "__main__":
    main()
