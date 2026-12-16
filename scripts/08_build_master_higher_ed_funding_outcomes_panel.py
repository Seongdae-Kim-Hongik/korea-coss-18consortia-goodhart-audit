#!/usr/bin/env python3
"""
Build the Unified Korean Higher Education Financial Support & Talent Outcomes
Master Panel (2015-2025, plus 2010-2025 AcademyInfo outcomes history) by merging:
  1. KASFO Central Government Univ x Program Census (2015-2025, 128,340 rows)
     with MUTUALLY EXCLUSIVE flagship program classification (zero double-counting!)
  2. KASFO Local Government Univ x Program Census (2015-2025, if downloaded)
  3. Existing 07_SNU_CTL 29-indicator University Supermaster (2015-2025)
  4. Newly downloaded 24 AcademyInfo Indicators (2010-2026, 416 files):
     - Primary Outcomes: employment rate, 1st-4th retention rates, on-campus jobs (gaming proxy!),
       grad-school advancement rate (old 044 + new 290), student startups (founders, firms, jobs, sales, gov support),
       faculty startups, tech transfer contracts & royalties, domestic/intl patents
     - Activity & Infrastructure/Spending-Mix: contract depts, customized curricula, industry faculty,
       building ratio, endowments, private & national university accounting spending mix!
"""
import os, re, csv, gzip, json, zipfile, warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "./DATA_ROOT"
AC_NEW = os.path.join(BASE, "02_Raw_Data", "AcademyInfo_New")
PROC = os.path.join(BASE, "03_Processed_Datasets")
SNU_CTL_PROC = "./DATA_ROOT/snu_ctl_processed"

RENAME_MAP = {
    "국립강릉원주대학교": "강릉원주대학교",
    "국립공주대학교": "공주대학교",
    "국립군산대학교": "군산대학교",
    "국립금오공과대학교": "금오공과대학교",
    "국립목포대학교": "목포대학교",
    "국립목포해양대학교": "목포해양대학교",
    "국립부경대학교": "부경대학교",
    "국립순천대학교": "순천대학교",
    "국립안동대학교": "안동대학교",
    "국립창원대학교": "창원대학교",
    "국립한경대학교": "한경국립대학교",
    "한경대학교": "한경국립대학교",
    "국립한국교통대학교": "한국교통대학교",
    "국립한국해양대학교": "한국해양대학교",
    "국립한밭대학교": "한밭대학교",
    "경상대학교": "경상국립대학교",
    "한국산업기술대학교": "한국공학대학교",
    "동국대학교(경주)": "동국대학교(WISE)",
    "연세대학교(원주)": "연세대학교(미래)",
    "강남대학교": "강남대학교",
    "한양대학교(ERICA)": "한양대학교(ERICA)",
}

def norm_univ(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s).strip().replace(" ", "")
    s = s.replace("(본교)", "").replace("_본교", "").replace("_분교", "")
    # Remove trailing _제1캠퍼스 if any
    s = s.replace("_제1캠퍼스", "")
    return RENAME_MAP.get(s, s)

def to_num(v):
    if v is None:
        return np.nan
    s = str(v).replace(",", "").replace("%", "").strip()
    if not s or s in ("-", "nan", "None"):
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan

def read_xlsx_fast_xml(fp):
    """Fast pure-XML reader immune to AcademyInfo's 'cumstomWidth' XML typo."""
    with zipfile.ZipFile(fp, "r") as zf:
        names = zf.namelist()
        ss = []
        ss_name = next((n for n in names if n.lower().endswith("sharedstrings.xml")), None)
        if ss_name:
            root = ET.fromstring(zf.read(ss_name))
            ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
            for si in root.findall(ns + "si"):
                ss.append("".join(t.text or "" for t in si.iter(ns + "t")))
        sheets = sorted([n for n in names if "worksheets/" in n.lower() and n.lower().endswith(".xml")])
        root = ET.fromstring(zf.read(sheets[0]))
        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""

        def col_idx(ref):
            s = "".join(ch for ch in ref if ch.isalpha())
            n = 0
            for ch in s:
                n = n * 26 + (ord(ch.upper()) - ord("A") + 1)
            return n - 1

        grid = []
        max_c = 0
        for row in root.findall(f".//{ns}sheetData/{ns}row"):
            rmap = {}
            for c in row.findall(ns + "c"):
                ci = col_idx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t", "")
                v = c.find(ns + "v")
                if v is not None and v.text is not None:
                    val = ss[int(v.text)] if t == "s" and int(v.text) < len(ss) else v.text
                else:
                    ist = c.find(ns + "is")
                    val = "".join(x.text or "" for x in ist.iter(ns + "t")) if ist is not None else ""
                rmap[ci] = str(val).replace("\n", " ").strip()
                if ci + 1 > max_c:
                    max_c = ci + 1
            if rmap:
                grid.append(rmap)
        # Convert to 2D list
        out = []
        for rmap in grid:
            out.append([rmap.get(i, "") for i in range(max_c)])
        return out

def read_xls_fast_xlrd(fp):
    import xlrd
    wb = xlrd.open_workbook(fp)
    sh = wb.sheet_by_index(0)
    out = []
    for r in range(sh.nrows):
        row = []
        for c in range(sh.ncols):
            v = sh.cell_value(r, c)
            if isinstance(v, float) and v.is_integer():
                row.append(str(int(v)))
            else:
                row.append(str(v).replace("\n", " ").strip())
        out.append(row)
    return out

def parse_ac_table(fp):
    """Parse an AcademyInfo XLSX or XLS into DataFrame with hierarchical forward-filled headers."""
    if fp.endswith(".xlsx"):
        grid = read_xlsx_fast_xml(fp)
    elif fp.endswith(".xls"):
        grid = read_xls_fast_xlrd(fp)
    else:
        return None
    if len(grid) < 5:
        return None
    # Find header start row containing 기준연도 / 기준년도 / 연도 / 년도 and 학교
    hdr_idx = None
    for i in range(min(12, len(grid))):
        row_s = " ".join(grid[i][:8])
        if any(k in row_s for k in ("기준연도", "기준년도", "연도", "년도")) and ("학교" in row_s):
            hdr_idx = i
            break
    if hdr_idx is None:
        return None

    # Find first data row: col 0 is a 4-digit year (2006..2026) or col 1 is 대학교/산업대학/교육대학
    data_start = None
    for i in range(hdr_idx + 1, min(hdr_idx + 8, len(grid))):
        c0 = grid[i][0].strip()
        c1 = grid[i][1].strip() if len(grid[i]) > 1 else ""
        if re.match(r"^20[012]\d(\.0)?$", c0) or c1 in ("대학교", "산업대학", "교육대학", "각종학교(대학)", "기술대학", "사이버대학(대학)"):
            data_start = i
            break
    if data_start is None:
        return None

    nc = len(grid[hdr_idx])
    # Forward-fill each header row horizontally
    hdr_rows = []
    for r in range(hdr_idx, data_start):
        cur = ""
        filled = []
        for c in range(nc):
            v = grid[r][c].strip() if c < len(grid[r]) else ""
            if v:
                cur = v
            filled.append(cur)
        hdr_rows.append(filled)

    col_names = []
    for c in range(nc):
        parts = []
        for hr in hdr_rows:
            v = hr[c]
            if v and (not parts or parts[-1] != v):
                parts.append(v)
        col_names.append(" > ".join(parts))

    # Extract data rows (forward-fill year if blank in merged cells!)
    # Also fallback to year from filename (disclosure year - 1 or disclosure year)
    m_fy = re.search(r"(20[012]\d)년", os.path.basename(fp))
    file_disc_yr = int(m_fy.group(1)) if m_fy else None

    data_rows = []
    last_yr = None
    for r in range(data_start, len(grid)):
        row = grid[r]
        c0 = row[0].strip()
        if re.match(r"^20[012]\d(\.0)?$", c0):
            last_yr = int(float(c0))
        sch_idx = None
        for ci in range(min(8, len(col_names))):
            if "학교명" in col_names[ci] or col_names[ci].endswith("학교"):
                sch_idx = ci
                break
        if sch_idx is None:
            sch_idx = 5
        sch = row[sch_idx].strip() if sch_idx < len(row) else ""
        if not sch or sch in ("합계", "총계", "전체", "소계") or "합계" in sch:
            continue
        yr_use = last_yr if last_yr is not None else file_disc_yr
        if yr_use is None:
            continue
        row_copy = list(row)
        row_copy[0] = yr_use
        data_rows.append(row_copy)

    if not data_rows:
        return None
    df = pd.DataFrame(data_rows, columns=[f"C{i:02d}__{n}" for i, n in enumerate(col_names)])
    df["data_year"] = df.iloc[:, 0].astype(int)
    df["disc_year"] = file_disc_yr
    # Find school column
    sch_col = next((c for c in df.columns[:8] if "학교명" in c or c.endswith("학교")), df.columns[5])
    df["univ_norm"] = df[sch_col].apply(norm_univ)
    df["univ_raw"] = df[sch_col].astype(str).str.strip()
    # Keep 4-year universities (대학교, 산업대학, 교육대학, 각종학교(대학))
    kind_col = next((c for c in df.columns[:6] if "학교종류" in c), None)
    if kind_col:
        df["school_type"] = df[kind_col].astype(str).str.strip()
    return df

def find_col(df, *must_have, exclude=()):
    for c in df.columns:
        c_ns = c.replace(" ", "")
        if all(m.replace(" ", "") in c_ns for m in must_have) and not any(ex.replace(" ", "") in c_ns for ex in exclude):
            return c
    return None

# 1. MUTUALLY EXCLUSIVE KASFO CENTRAL GRANT CLASSIFICATION (2015-2025)
def classify_program_exclusive(prog_name):
    p = str(prog_name).replace(" ", "")
    # Order matters! Specific sub-programs FIRST before parent umbrella titles (like RISE / RIS)
    if any(k in p for k in ["혁신융합대학", "혁신공유대학", "디지털신기술인재양성"]):
        return "COSS"
    if any(k in p for k in ["LINC", "산학협력선도대학", "산학연협력선도대학"]):
        return "LINC"
    if any(k in p for k in ["BK21", "두뇌한국"]):
        return "BK21"
    if any(k in p for k in ["SW중심대학", "소프트웨어중심대학"]):
        return "SWUniv"
    if any(k in p for k in ["글로컬대학"]):
        return "Glocal30"
    if any(k in p for k in ["반도체특성화대학", "첨단산업특성화대학", "첨단산업인재양성부트캠프", "반도체전공트랙"]):
        return "HighTech_Semicon"
    if any(k in p for k in ["창업중심대학", "초기창업패키지", "예비창업패키지", "창업선도대학", "실험실특화형", "대학창업"]):
        return "Startup_Grant"
    if any(k in p for k in ["국립대학육성", "국립대학혁신지원", "PoINT"]):
        return "NationalUniv"
    if any(k in p for k in ["대학혁신지원", "잘가르치는대학", "학부교육선도", "ACE", "대학특성화", "CK-", "프라임", "PRIME", "코어", "CORE"]):
        return "UnivInnovation"
    if any(k in p for k in ["지역혁신중심대학지원", "RISE"]):
        return "RISE"
    if any(k in p for k in ["지자체-대학협력기반", "지역혁신사업(RIS)", "지역혁신플랫폼", "지방대학활성화"]):
        return "RIS_Regional"
    if any(k in p for k in ["국가장학금", "장학금", "근로장학"]):
        return "Scholarship_Natl"
    if any(k in p for k in ["국립대학인건비", "국립대학시설확충", "출연지원"]):
        return "Base_National_Ops"
    return "Other_Central"

def build_kasfo_panel():
    fp = os.path.join(PROC, "KASFO_Central_Univ_x_Program_2015_2025.csv.gz")
    df = pd.read_csv(fp)
    df["univ_norm"] = df["univ_name"].apply(norm_univ)
    df["prog_cat"] = df["program_name"].apply(classify_program_exclusive)
    df["amt_eok"] = df["amount_krw_thousand"] / 1e5  # 1억 원 = 100,000 천원

    # Program-level 11-year summary
    prog_sum = df.groupby(["prog_cat", "year"]).agg(
        total_eok=("amt_eok", "sum"),
        n_univs=("univ_norm", "nunique"),
        n_rows=("program_name", "count"),
    ).reset_index()
    prog_sum.to_csv(os.path.join(PROC, "KASFO_Flagship_Programs_2015_2025_ByYear.csv"), index=False, encoding="utf-8-sig")

    overall_sum = df.groupby("prog_cat").agg(
        cum_trillion_krw=("amt_eok", lambda s: round(s.sum() / 1e4, 3)),
        min_year=("year", "min"),
        max_year=("year", "max"),
        n_years=("year", "nunique"),
        n_unique_univs=("univ_norm", "nunique"),
    ).sort_values("cum_trillion_krw", ascending=False).reset_index()
    overall_sum.to_csv(os.path.join(PROC, "KASFO_Flagship_Programs_2015_2025_Summary.csv"), index=False, encoding="utf-8-sig")
    print("=== KASFO MUTUALLY EXCLUSIVE PROGRAM SUMMARY (2015-2025) ===", flush=True)
    print(overall_sum.to_string(index=False), flush=True)

    # Pivot by (year, univ_norm) x prog_cat
    piv = df.pivot_table(index=["year", "univ_norm"], columns="prog_cat", values="amt_eok", aggfunc="sum", fill_value=0.0).reset_index()
    piv.columns = ["year", "univ_norm"] + [f"grant_{c}_eok" for c in piv.columns[2:]]

    # Also aggregate by biz_purpose (HRD, R&D, etc.) and total
    tot = df.groupby(["year", "univ_norm"]).agg(
        kasfo_region=("region", "first"),
        kasfo_total_central_eok=("amt_eok", "sum"),
        kasfo_n_programs=("program_name", "nunique"),
        kasfo_hrd_eok=("amt_eok", lambda s: s[df.loc[s.index, "biz_purpose"].str.contains("HRD|인력양성", na=False)].sum()),
        kasfo_rd_eok=("amt_eok", lambda s: s[df.loc[s.index, "biz_purpose"].str.contains("R&D|연구개발", na=False)].sum()),
        kasfo_general_eok=("amt_eok", lambda s: s[df.loc[s.index, "biz_type"].str.contains("일반지원", na=False)].sum()),
    ).reset_index()

    kasfo_u = pd.merge(tot, piv, on=["year", "univ_norm"], how="left")

    # Competitive/Flagship Talent & Innovation Grant Subtotal (excluding national scholarships & base national salaries/buildings)
    flag_cols = [c for c in kasfo_u.columns if c.startswith("grant_") and c not in ("grant_Scholarship_Natl_eok", "grant_Base_National_Ops_eok", "grant_Other_Central_eok")]
    kasfo_u["grant_flagship_total_eok"] = kasfo_u[flag_cols].sum(axis=1)
    kasfo_u["n_flagship_programs_active"] = (kasfo_u[flag_cols] > 0).sum(axis=1)
    # Indicator dummies for each flagship program
    for fc in flag_cols:
        short = fc.replace("grant_", "has_").replace("_eok", "")
        kasfo_u[short] = (kasfo_u[fc] > 0).astype(int)

    # Merge Local Gov KASFO if already completed
    lg_fp = os.path.join(PROC, "KASFO_LocalGov_Univ_x_Program_2015_2025.csv.gz")
    if os.path.exists(lg_fp) and os.path.getsize(lg_fp) > 1000:
        lg = pd.read_csv(lg_fp)
        lg["univ_norm"] = lg["univ_name"].apply(norm_univ)
        lg["amt_eok"] = lg["amount_krw_thousand"] / 1e5
        lg_u = lg.groupby(["year", "univ_norm"]).agg(
            kasfo_local_gov_eok=("amt_eok", "sum"),
            kasfo_local_n_progs=("program_name", "nunique"),
        ).reset_index()
        kasfo_u = pd.merge(kasfo_u, lg_u, on=["year", "univ_norm"], how="left")
        kasfo_u["kasfo_local_gov_eok"] = kasfo_u["kasfo_local_gov_eok"].fillna(0.0)
        print(f"Merged KASFO LocalGov panel: {len(lg_u):,} univ-years", flush=True)

    return kasfo_u

def extract_ac_folder(folder_name, extractor_fn, year_col_mode="data_year"):
    dp = os.path.join(AC_NEW, folder_name)
    if not os.path.isdir(dp):
        return pd.DataFrame()
    files = sorted([f for f in os.listdir(dp) if f.endswith((".xlsx", ".xls"))])
    frames = []
    for fn in files:
        try:
            df = parse_ac_table(os.path.join(dp, fn))
            if df is None or df.empty:
                continue
            sub = extractor_fn(df)
            if sub is not None and not sub.empty:
                frames.append(sub)
        except Exception as e:
            print(f"  [WARN {folder_name}/{fn}] {e}", flush=True)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    # Deduplicate by (year, univ_norm), keeping the latest disclosure year if multiple
    out = out.sort_values(["year", "univ_norm", "disc_year"]).drop_duplicates(["year", "univ_norm"], keep="last")
    out = out.drop(columns=["disc_year"], errors="ignore")
    print(f"[PARSED {folder_name}] {len(out):,} univ-years ({out['year'].min()}-{out['year'].max()}) | cols={list(out.columns[2:])}", flush=True)
    return out

def ext_046(df):
    c_emp = find_col(df, "취업률")
    c_ret1 = find_col(df, "유지", "1차")
    c_ret2 = find_col(df, "유지", "2차")
    c_ret3 = find_col(df, "유지", "3차")
    c_ret4 = find_col(df, "유지", "4차")
    c_oncamp = find_col(df, "교내취업")
    # Graduates & employed (sum male+female if split, or take total)
    grad_cols = [c for c in df.columns if "졸업자(A)" in c]
    adv_cols = [c for c in df.columns if "진학자(C)" in c]
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_emp: res["emp_rate_pct"] = df[c_emp].apply(to_num)
    if c_ret1: res["emp_retention_1st_pct"] = df[c_ret1].apply(to_num)
    if c_ret2: res["emp_retention_2nd_pct"] = df[c_ret2].apply(to_num)
    if c_ret3: res["emp_retention_3rd_pct"] = df[c_ret3].apply(to_num)
    if c_ret4: res["emp_retention_4th_pct"] = df[c_ret4].apply(to_num)
    if c_oncamp: res["emp_oncampus_n"] = df[c_oncamp].apply(to_num)
    if grad_cols:
        res["graduates_total_n"] = df[grad_cols].applymap(to_num).sum(axis=1, min_count=1)
    if adv_cols:
        res["advancers_total_n"] = df[adv_cols].applymap(to_num).sum(axis=1, min_count=1)
    return res

def ext_grad_adv(df):
    c_rate = find_col(df, "진학률")
    grad_cols = [c for c in df.columns if "대학원" in c]
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_rate: res["grad_advancement_rate_pct"] = df[c_rate].apply(to_num)
    if grad_cols:
        res["grad_school_advancers_n"] = df[grad_cols].applymap(to_num).sum(axis=1, min_count=1)
    return res

def ext_182(df):
    c_founders = find_col(df, "창업자 수")
    c_f_in = find_col(df, "창업기업 수", "교내")
    c_f_out = find_col(df, "창업기업 수", "교외")
    c_jobs = find_col(df, "고용인원")
    c_sales = find_col(df, "매출액")
    c_space = find_col(df, "전용공간")
    c_sup_univ = find_col(df, "지원액", "교비")
    c_sup_gov = find_col(df, "정부 및 지자체")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_founders: res["student_startup_founders_n"] = df[c_founders].apply(to_num)
    if c_f_in and c_f_out:
        res["student_startup_firms_n"] = df[c_f_in].apply(to_num).fillna(0) + df[c_f_out].apply(to_num).fillna(0)
    elif c_f_in:
        res["student_startup_firms_n"] = df[c_f_in].apply(to_num)
    if c_jobs: res["student_startup_jobs_n"] = df[c_jobs].apply(to_num)
    if c_sales: res["student_startup_sales_eok"] = df[c_sales].apply(to_num) / 1e8
    if c_space: res["student_startup_space_sqm"] = df[c_space].apply(to_num)
    if c_sup_univ: res["student_startup_support_univ_eok"] = df[c_sup_univ].apply(to_num) / 1e8
    if c_sup_gov: res["student_startup_support_gov_eok"] = df[c_sup_gov].apply(to_num) / 1e8
    return res

def ext_180(df):
    c_founders = find_col(df, "창업자 수")
    c_jobs = find_col(df, "고용인원")
    c_sales = find_col(df, "매출액")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_founders: res["faculty_startup_founders_n"] = df[c_founders].apply(to_num)
    if c_jobs: res["faculty_startup_jobs_n"] = df[c_jobs].apply(to_num)
    if c_sales: res["faculty_startup_sales_eok"] = df[c_sales].apply(to_num) / 1e8
    return res

def ext_178(df):
    c_cnt = find_col(df, "건수")
    c_fee = find_col(df, "수입료")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_cnt: res["tech_transfer_contracts_n"] = df[c_cnt].apply(to_num)
    if c_fee: res["tech_transfer_royalty_eok"] = df[c_fee].apply(to_num) / 1e8
    return res

def ext_179(df):
    c_da = find_col(df, "국내특허", "출원")
    c_dr = find_col(df, "국내특허", "등록")
    c_ia = find_col(df, "해외특허", "출원")
    c_ir = find_col(df, "해외특허", "등록")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_da: res["patent_dom_app_n"] = df[c_da].apply(to_num)
    if c_dr: res["patent_dom_reg_n"] = df[c_dr].apply(to_num)
    if c_ia: res["patent_intl_app_n"] = df[c_ia].apply(to_num)
    if c_ir: res["patent_intl_reg_n"] = df[c_ir].apply(to_num)
    return res

def ext_196(df):
    c_ca = find_col(df, "중앙", "금액")
    c_la = find_col(df, "지자체", "금액")
    c_ta = find_col(df, "총 금액")
    c_tc = find_col(df, "총 수혜건수")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_ca: res["ac196_central_grant_eok"] = df[c_ca].apply(to_num) / 1e8
    if c_la: res["ac196_local_grant_eok"] = df[c_la].apply(to_num) / 1e8
    if c_ta: res["ac196_total_grant_eok"] = df[c_ta].apply(to_num) / 1e8
    if c_tc: res["ac196_total_grant_cnt"] = df[c_tc].apply(to_num)
    return res

def ext_100_private_acct(df):
    c_gov = find_col(df, "국고보조금")
    c_pay = find_col(df, "지출", "보수")
    c_ops = find_col(df, "관리운영비")
    c_res_stu = find_col(df, "연구학생경비")
    c_asset = find_col(df, "자산및부채지출") or find_col(df, "고정자산매입지출")
    c_tot = find_col(df, "자금지출합계")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_gov: res["priv_acct_gov_subsidy_eok"] = df[c_gov].apply(to_num) / 1e8
    if c_pay: res["priv_acct_payroll_eok"] = df[c_pay].apply(to_num) / 1e8
    if c_ops: res["priv_acct_admin_ops_eok"] = df[c_ops].apply(to_num) / 1e8
    if c_res_stu: res["priv_acct_research_student_eok"] = df[c_res_stu].apply(to_num) / 1e8
    if c_asset: res["priv_acct_capital_asset_eok"] = df[c_asset].apply(to_num) / 1e8
    if c_tot: res["priv_acct_total_exp_eok"] = df[c_tot].apply(to_num) / 1e8
    return res

def ext_074_natl_acct(df):
    c_emp_st = find_col(df, "취업 및 창업")
    c_stu_act = find_col(df, "학생활동")
    c_fac = find_col(df, "학교교육여건개선", "시설확충비")
    c_lab = find_col(df, "실험실 및 강의실")
    c_res = find_col(df, "학술연구활동지원")
    c_sch = find_col(df, "교육복지지원", "장학금")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_emp_st: res["natl_acct_emp_startup_eok"] = df[c_emp_st].apply(to_num) / 1e8
    if c_stu_act: res["natl_acct_student_activity_eok"] = df[c_stu_act].apply(to_num) / 1e8
    if c_fac: res["natl_acct_facility_exp_eok"] = df[c_fac].apply(to_num) / 1e8
    if c_lab: res["natl_acct_lab_classroom_eok"] = df[c_lab].apply(to_num) / 1e8
    if c_res: res["natl_acct_research_support_eok"] = df[c_res].apply(to_num) / 1e8
    if c_sch: res["natl_acct_scholarship_eok"] = df[c_sch].apply(to_num) / 1e8
    return res

def ext_123_iacf(df):
    c_in = find_col(df, "현금유입액", "소계") or find_col(df, "운영활동현금유입")
    c_inv = find_col(df, "투자활동현금유출")
    c_out = find_col(df, "현금유출액", "소계")
    res = pd.DataFrame({"year": df["data_year"], "disc_year": df["disc_year"], "univ_norm": df["univ_norm"]})
    if c_in: res["iacf_cash_inflow_eok"] = df[c_in].apply(to_num) / 1e8
    if c_inv: res["iacf_invest_outflow_eok"] = df[c_inv].apply(to_num) / 1e8
    if c_out: res["iacf_cash_outflow_eok"] = df[c_out].apply(to_num) / 1e8
    return res

def main():
    kasfo_u = build_kasfo_panel()

    # Load existing 29-indicator SNU CTL university supermaster
    snu_fp = os.path.join(SNU_CTL_PROC, "12_SNU_CTL_29지표_전국대학_11년슈퍼마스터_2015_2025.csv")
    if not os.path.exists(snu_fp):
        cands = [f for f in os.listdir(SNU_CTL_PROC) if "29" in f and f.endswith(".csv")]
        snu_fp = os.path.join(SNU_CTL_PROC, cands[0]) if cands else None

    ac_046 = extract_ac_folder("046_졸업생_취업현황_전수", ext_046)
    ac_044 = extract_ac_folder("044_졸업생_진학현황_구", ext_grad_adv)
    ac_290 = extract_ac_folder("290_졸업생_진학현황_신", ext_grad_adv)
    ac_adv = pd.concat([ac_044, ac_290], ignore_index=True).sort_values(["year", "univ_norm"]).drop_duplicates(["year", "univ_norm"], keep="last")
    ac_182 = extract_ac_folder("182_학생_창업_및_창업지원", ext_182)
    ac_180 = extract_ac_folder("180_교원_창업_및_창업지원", ext_180)
    ac_178 = extract_ac_folder("178_기술이전_수입료_계약실적", ext_178)
    ac_179 = extract_ac_folder("179_특허_출원_등록실적", ext_179)
    ac_196 = extract_ac_folder("196_재정지원사업_수혜실적", ext_196)
    ac_100 = extract_ac_folder("100_사립대_교비회계_통합_결산", ext_100_private_acct)
    ac_074 = extract_ac_folder("074_국공립대_대학회계_결산", ext_074_natl_acct)
    ac_123 = extract_ac_folder("123_산학협력단_현금흐름표_결산", ext_123_iacf)

    # Merge all AcademyInfo tables onto 2008-2025 full outcomes panel
    master_ac = ac_046.copy()
    for df_add in [ac_adv, ac_182, ac_180, ac_178, ac_179, ac_196, ac_100, ac_074, ac_123]:
        if not df_add.empty:
            master_ac = pd.merge(master_ac, df_add, on=["year", "univ_norm"], how="outer")

    # Merge existing 29-indicator SNU CTL supermaster (adds dropout, per-student edu cost, faculty research, field training, capstone, startup courses!)
    if snu_fp and os.path.exists(snu_fp):
        snu = pd.read_csv(snu_fp)
        ucol = next((c for c in snu.columns if c in ("univ_norm", "school_norm", "school", "학교명", "school_name", "univ_name")), None)
        ycol = next((c for c in snu.columns if c in ("year", "기준연도")), None)
        if ucol and ycol:
            snu["univ_norm"] = snu[ucol].apply(norm_univ)
            snu["year"] = pd.to_numeric(snu[ycol], errors="coerce")
            snu = snu.dropna(subset=["year"])
            snu["year"] = snu["year"].astype(int)
            keep_snu = ["year", "univ_norm"] + [c for c in snu.columns if c not in ("year", "univ_norm", ucol, ycol) and c not in master_ac.columns]
            snu_dedup = snu[keep_snu].drop_duplicates(["year", "univ_norm"])
            master_ac = pd.merge(master_ac, snu_dedup, on=["year", "univ_norm"], how="outer")
            print(f"Merged existing SNU CTL 29-indicator supermaster (+{len(keep_snu)-2} cols)", flush=True)

    # Merge KASFO (2015-2025) with AcademyInfo outcomes (2008-2025)
    full_panel = pd.merge(kasfo_u, master_ac, on=["year", "univ_norm"], how="outer")
    full_panel = full_panel.sort_values(["univ_norm", "year"]).reset_index(drop=True)

    # Save BOTH: (a) Full 2008-2025 extended panel, and (b) Core 2015-2025 matched KASFO+Outcomes panel
    out_ext = os.path.join(PROC, "MASTER_KOREA_HIGHERED_EXTENDED_2008_2025.csv")
    full_panel.to_csv(out_ext, index=False, encoding="utf-8-sig")

    core = full_panel[(full_panel["year"] >= 2015) & (full_panel["year"] <= 2025) & (full_panel["kasfo_total_central_eok"].notna() | full_panel["emp_rate_pct"].notna())].copy()
    out_core = os.path.join(PROC, "MASTER_KOREA_HIGHERED_FUNDING_OUTCOMES_2015_2025.csv")
    core.to_csv(out_core, index=False, encoding="utf-8-sig")

    matched = core[core["kasfo_total_central_eok"].notna() & core["emp_rate_pct"].notna()]
    print("\n=== MASTER PANEL BUILD COMPLETE ===", flush=True)
    print(f"Extended Panel (2008-2025): {full_panel.shape[0]:,} rows x {full_panel.shape[1]} cols -> {out_ext}", flush=True)
    print(f"Core Panel (2015-2025):     {core.shape[0]:,} rows x {core.shape[1]} cols -> {out_core}", flush=True)
    print(f"Exact KASFO x Employment Matched Univ-Years (2015-2025): {len(matched):,} rows ({matched['univ_norm'].nunique()} unique universities!)", flush=True)
    for col in ["emp_rate_pct", "emp_retention_4th_pct", "grad_advancement_rate_pct", "student_startup_firms_n", "tech_transfer_royalty_eok", "patent_dom_reg_n", "priv_acct_capital_asset_eok", "natl_acct_facility_exp_eok"]:
        if col in core.columns:
            print(f"  Non-null {col:32s}: {core[col].notna().sum():5d}", flush=True)

if __name__ == "__main__":
    main()
