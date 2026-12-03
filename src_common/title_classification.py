"""Clean job titles and assign each one a standardized role (docs/adr/0003).

This is the only copy of the title cleaning, the role taxonomy and the
classifier. The main dataset's preprocessing notebook and the small dataset's
salary notebook both use it, so a title gets the same role in both datasets.
"""

import html
import re

import numpy as np
import pandas as pd

# Postings below this similarity are treated as unclassified (docs/GLOSSARY.md).
MIN_TITLE_SIMILARITY = 0.45
VOLUNTEER = r"\s*volunteer\s*:"

# Pay, bracketed text, requisition IDs and similar noise lower the similarity
# of correct matches, e.g. "travel nurse rn - icu - $2,126 per week".
TITLE_NOISE = [
    r"\$\s?[\d,.]+k?(\s*(?:to|-)\s*\$?\s?[\d,.]+k?)?(\s*(?:per|/|an?)\s*(?:week|wk|hour|hr|year|yr|month|shift))?",  # pay
    r"\b(?:make|earn|up to)\s*$",                               # left over after pay removal
    r"\bjob in\b.*$",                                           # "... job in denver, co"
    r"#\s*\w*\d\w*",                                            # "#3414"
    r"\b(?:req(?:uisition)?|job)\s*(?:id|#|no\.?)?\s*:?\s*\w*\d{3,}\w*",  # requisition IDs
    r"\b\w*\d{4,}\w*\b",                                        # long codes such as 23943785expplat
    r"^travel\s+(?=(?:\w+\s+)?(?:nurse|rn|lpn|cna|technologist|therapist|tech)\b)",
]
BRACKETED = r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}"


def _strip_noise(title, brackets):
    """Remove TITLE_NOISE and either bracketed text (brackets=True) or just the bracket characters."""
    title = re.sub(BRACKETED, " ", title) if brackets else re.sub(r"[()\[\]{}]", " ", title)
    for pattern in TITLE_NOISE:
        title = re.sub(pattern, " ", title)
    title = re.sub(r"\s*([-–|/,:;])\s*(?=[-–|/,:;]|$)", " ", title)   # dangling separators
    return re.sub(r"\s+", " ", title).strip(" -–|/,:;.*")


def clean_job_title(title):
    """Lower-case a raw title and strip pay, IDs and similar noise; return "" for missing titles."""
    if pd.isna(title):
        return ""
    title = html.unescape(str(title)).lower()
    # A title that is only a bracket, e.g. "(it generalist)", keeps its contents.
    return _strip_noise(title, brackets=True) or _strip_noise(title, brackets=False)


def is_volunteer(titles):
    """Mark volunteer postings, which are not jobs (ADR 0003)."""
    return titles.str.lower().str.match(VOLUNTEER, na=False)


# Canonical roles by family, and the synonyms used to recognise them.
ROLE_FAMILIES = {
    "sales & business development": [
        "sales representative","inside sales representative","outside sales representative",
        "sales development representative","business development representative","sales consultant",
        "account executive","account manager","sales manager","business development manager",
        "customer success manager","customer service representative"],
    "retail": [
        "retail sales associate","cashier","store manager","assistant store manager",
        "retail supervisor","merchandising specialist","merchandising manager"],
    "administration": [
        "administrative assistant","executive assistant","receptionist","office manager",
        "administrative coordinator","data entry clerk"],
    "accounting": [
        "accountant","staff accountant","bookkeeper","accounting manager","controller",
        "assistant controller","accounts payable specialist","accounts receivable specialist",
        "payroll specialist","tax accountant","tax manager","auditor"],
    "finance": [
        "financial analyst","financial advisor","investment analyst","credit analyst","risk analyst",
        "treasury analyst","portfolio manager","mortgage loan officer","banker","underwriter"],
    "data & analytics": [
        "data analyst","business analyst","business intelligence analyst","data scientist",
        "data engineer","analytics engineer","operations analyst","product analyst",
        "marketing analyst","database administrator"],
    "artificial intelligence": [
        "machine learning engineer","ai engineer","ai researcher","machine learning scientist",
        "computer vision engineer","nlp engineer","generative ai engineer","mlops engineer"],
    "software development": [
        "software engineer","frontend developer","backend developer","full stack developer",
        "mobile developer","web developer","embedded software engineer","game developer",
        "qa engineer","software tester"],
    "it, cloud & infrastructure": [
        "devops engineer","cloud engineer","site reliability engineer","network engineer",
        "systems administrator","it support specialist","technical support specialist",
        "solutions architect","cloud architect","it manager"],
    "cybersecurity": [
        "cybersecurity analyst","security engineer","security architect","penetration tester",
        "information security manager"],
    "product & project management": [
        "project manager","program manager","product manager","product owner","scrum master",
        "project coordinator","project engineer"],
    "engineering": [
        "mechanical engineer","electrical engineer","civil engineer","industrial engineer",
        "manufacturing engineer","process engineer","quality engineer","design engineer",
        "automation engineer","controls engineer","chemical engineer","environmental engineer",
        "field engineer"],
    "construction": [
        "construction project manager","construction manager","construction superintendent",
        "construction estimator","site supervisor","civil engineering technician",
        "land surveyor"],
    "maintenance & technical": [
        "maintenance technician","maintenance supervisor","maintenance manager","service technician",
        "field service technician","automotive technician","electrical technician",
        "mechanical technician","hvac technician"],
    "manufacturing & production": [
        "production worker","production supervisor","production manager","machine operator",
        "manufacturing technician","assembly technician","quality inspector"],
    "supply chain & logistics": [
        "warehouse associate","warehouse supervisor","warehouse manager","material handler",
        "package handler","inventory specialist","logistics coordinator","logistics manager",
        "supply chain analyst","supply chain manager","procurement specialist","procurement manager",
        "buyer","delivery driver","truck driver","forklift operator"],
    "healthcare - nursing": [
        "registered nurse","licensed practical nurse","certified nursing assistant",
        "nurse practitioner","nurse manager"],
    "healthcare - clinical": [
        "medical assistant","physician assistant","patient care technician","phlebotomist",
        "physical therapist","occupational therapist","respiratory therapist",
        "radiologic technologist","ct technologist","medical technologist","pharmacist",
        "pharmacy technician","dental assistant","dental hygienist","licensed therapist",
        "behavior analyst",
        "allied health professional",
        "psychologist"],
    "healthcare - medical": [
        "physician","surgeon","medical director","clinical research coordinator",
        "clinical research associate","healthcare administrator",
        "veterinarian",
        "dentist"],
    "human resources": [
        "human resources assistant","human resources coordinator","human resources generalist",
        "human resources manager","human resources business partner","recruiter",
        "talent acquisition specialist","compensation and benefits specialist",
        "learning and development specialist","people operations specialist"],
    "marketing": [
        "marketing coordinator","marketing specialist","marketing manager","digital marketing specialist",
        "content marketing specialist","social media specialist","seo specialist","brand manager",
        "product marketing manager","market research analyst"],
    "communications & media": [
        "communications specialist","communications manager","public relations specialist",
        "copywriter","content writer","editor","journalist"],
    "design & creative": [
        "graphic designer","ux designer","ui designer","product designer","web designer",
        "interior designer","industrial designer","creative director"],
    "legal": [
        "attorney","legal counsel","paralegal","legal assistant","compliance specialist",
        "compliance manager"],
    "education": [
        "teacher","special education teacher","teaching assistant","instructor","professor",
        "academic advisor","school counselor"],
    "hospitality & food service": [
        "restaurant manager","cook","line cook","chef","server","bartender","barista",
        "host","housekeeper","hotel manager","front desk agent"],
    "operations & management": [
        "operations manager","assistant operations manager","general manager",
        "operations coordinator","operations specialist","business operations manager"],
    "consulting": [
        "management consultant","strategy consultant","technology consultant",
        "business consultant","financial consultant"],
    "science & research": [
        "research scientist","research associate","research assistant","laboratory technician",
        "laboratory manager","chemist","biologist"],
    "energy & utilities": [
        "energy analyst","energy engineer","power systems engineer","utility technician",
        "renewable energy engineer"],
    "real estate": [
        "real estate agent","property manager","leasing consultant","real estate analyst"],
    "insurance": [
        "insurance agent","claims adjuster","insurance underwriter","actuary"],
    "public sector & social services": [
        "social worker","case manager","program coordinator","public policy analyst",
        "government affairs specialist"],
    "skilled trades": [
        "electrician","plumber","carpenter","welder","machinist","mechanic","installer",
        "construction worker"],
    "security": ["security officer","security supervisor"],
    "personal services": [
        "personal trainer","fitness instructor","beautician","hair stylist","caregiver",
        "sports coach"],
}

ROLE_ALIASES = {
    "data analyst": ["analytics analyst","data analytics analyst","reporting analyst","data reporting analyst"],
    "business intelligence analyst": ["bi analyst","business intelligence specialist","bi reporting analyst"],
    "data scientist": ["applied data scientist","decision scientist"],
    "data engineer": ["data engineering specialist","data pipeline engineer"],
    "machine learning engineer": ["ml engineer","machine learning developer","deep learning engineer"],
    "machine learning scientist": ["ml scientist","applied machine learning scientist"],
    "ai engineer": ["artificial intelligence engineer","artificial intelligence developer"],
    "generative ai engineer": ["genai engineer","generative artificial intelligence engineer","llm engineer"],
    "nlp engineer": ["natural language processing engineer"],
    "mlops engineer": ["machine learning operations engineer"],
    "software engineer": ["software developer","application developer","application engineer"],
    "frontend developer": ["front end developer","frontend engineer","front end engineer"],
    "backend developer": ["back end developer","backend engineer","back end engineer"],
    "full stack developer": ["fullstack developer","full stack engineer","fullstack engineer"],
    "qa engineer": ["quality assurance engineer","software qa engineer"],
    "site reliability engineer": ["sre","site reliability specialist"],
    "systems administrator": ["system administrator","sysadmin"],
    "it support specialist": ["it support technician","desktop support specialist"],
    "registered nurse": ["rn","staff nurse","registered professional nurse"],
    "licensed practical nurse": ["lpn","licensed vocational nurse","lvn"],
    "certified nursing assistant": ["cna","nursing assistant"],
    "nurse practitioner": ["np","advanced practice nurse","advanced practice registered nurse",
                           "crna","certified registered nurse anesthetist","nurse anesthetist"],
    "physician assistant": ["pa"],
    "human resources generalist": ["hr generalist"],
    "human resources manager": ["hr manager"],
    "human resources business partner": ["hr business partner","hrbp"],
    "human resources coordinator": ["hr coordinator"],
    "human resources assistant": ["hr assistant"],
    "talent acquisition specialist": ["talent acquisition recruiter","talent acquisition partner"],
    "people operations specialist": ["people ops specialist"],
    "accounts payable specialist": ["ap specialist","accounts payable clerk"],
    "accounts receivable specialist": ["ar specialist","accounts receivable clerk"],
    "financial analyst": ["finance analyst"],
    "mortgage loan officer": ["loan officer","mortgage officer"],
    "sales representative": ["sales rep","salesperson"],
    "sales development representative": ["sdr"],
    "business development representative": ["bdr"],
    "customer service representative": ["customer service rep","customer support representative"],
    "retail sales associate": ["retail associate","store sales associate","store associate"],
    "physician": ["psychiatrist","neurologist","consultant psychiatrist","neurology physician",
                  "hospitalist","primary care physician"],
    "cashier": ["guest advocate"],
    "veterinarian": ["vet","associate veterinarian","veterinary doctor","dvm","small animal veterinarian"],
    "dentist": ["general dentist","associate dentist","dds","pediatric dentist"],
    "psychologist": ["clinical psychologist","licensed psychologist","school psychologist","neuropsychologist"],
    "land surveyor": ["surveyor","professional land surveyor","survey party chief"],
    "allied health professional": ["allied health","travel allied health professional","allied health clinician"],
    "sports coach": ["coach","head coach","assistant coach","athletic coach"],
    "assistant store manager": ["store assistant manager"],
    "attorney": ["lawyer","associate attorney"],
    "special education teacher": ["special ed teacher","special education instructor"],
    "ux designer": ["user experience designer"],
    "ui designer": ["user interface designer"],
}

ROLE_TAXONOMY = {
    role: {"family": family, "aliases": ROLE_ALIASES.get(role, [])}
    for family, roles in ROLE_FAMILIES.items()
    for role in roles
}
ROLE_TO_FAMILY = {role: info["family"] for role, info in ROLE_TAXONOMY.items()}

RESULT_COLUMNS = [
    "job_title_clean", "standardized_role", "matched_alias", "similarity",
    "second_role", "second_alias", "second_similarity", "margin",
    "classification_method",
]


def prepare_aliases(role_taxonomy=ROLE_TAXONOMY):
    """Return every role's cleaned aliases, minus aliases claimed by two roles, and those conflicts."""
    rows = []
    for role, info in role_taxonomy.items():
        aliases = [clean_job_title(alias) for alias in [role] + info.get("aliases", [])]
        for alias in dict.fromkeys(alias for alias in aliases if alias):
            rows.append({"canonical_role": role, "family": info.get("family"), "alias": alias})
    aliases = pd.DataFrame(rows)
    conflicts = aliases.groupby("alias")["canonical_role"].nunique()
    conflicts = conflicts[conflicts > 1]
    return aliases[~aliases["alias"].isin(conflicts.index)].reset_index(drop=True), conflicts


def encode_aliases(model, aliases, encode_batch_size=64):
    """Embed every alias once and index the aliases of each role."""
    embeddings = model.encode(
        aliases["alias"].tolist(), batch_size=encode_batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    roles = aliases["canonical_role"].drop_duplicates().tolist()
    indices = {role: np.where(aliases["canonical_role"].values == role)[0] for role in roles}
    return embeddings, roles, indices


def classify_titles_in_chunks(
    titles, model, alias_df, alias_embeddings, canonical_roles, role_alias_indices,
    encode_batch_size=64, chunk_size=2000,
):
    """Give each title the role whose closest alias is most similar, and the runner-up."""
    if len(titles) == 0:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    output = []
    n_titles = len(titles)
    for start in range(0, n_titles, chunk_size):
        end = min(start + chunk_size, n_titles)
        chunk_titles = titles.iloc[start:end].tolist()
        title_embeddings = model.encode(
            chunk_titles, batch_size=encode_batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        alias_sim = title_embeddings @ alias_embeddings.T
        n = len(chunk_titles)
        rows = np.arange(n)

        role_scores = np.empty((n, len(canonical_roles)), dtype=np.float32)
        best_aliases = np.empty((n, len(canonical_roles)), dtype=object)
        for role_idx, role in enumerate(canonical_roles):
            idx = role_alias_indices[role]
            scores = alias_sim[:, idx]
            local_best = np.argmax(scores, axis=1)
            role_scores[:, role_idx] = scores[rows, local_best]
            best_aliases[:, role_idx] = alias_df.iloc[idx]["alias"].to_numpy()[local_best]

        top2 = np.argpartition(role_scores, -2, axis=1)[:, -2:]
        score_a = role_scores[rows, top2[:, 0]]
        score_b = role_scores[rows, top2[:, 1]]
        b_best = score_b > score_a
        best_idx = np.where(b_best, top2[:, 1], top2[:, 0])
        second_idx = np.where(b_best, top2[:, 0], top2[:, 1])
        best_score = role_scores[rows, best_idx]
        second_score = role_scores[rows, second_idx]

        output.append(pd.DataFrame({
            "job_title_clean": chunk_titles,
            "standardized_role": [canonical_roles[i] for i in best_idx],
            "matched_alias": best_aliases[rows, best_idx],
            "similarity": best_score,
            "second_role": [canonical_roles[i] for i in second_idx],
            "second_alias": best_aliases[rows, second_idx],
            "second_similarity": second_score,
            "margin": best_score - second_score,
            "classification_method": "embedding",
        }))
        print(f"Classified {end:,} / {n_titles:,} unique non-exact titles", flush=True)

    return pd.concat(output, ignore_index=True)


def exact_matches(titles, aliases):
    """Split unique titles into those that equal an alias, with their role, and the rest."""
    lookup = aliases.drop_duplicates("alias").set_index("alias")
    exact = pd.DataFrame({"job_title_clean": titles})
    exact["standardized_role"] = exact["job_title_clean"].map(lookup["canonical_role"])
    exact["role_family"] = exact["job_title_clean"].map(lookup["family"])
    matched = exact["standardized_role"].notna()
    exact = exact.loc[matched].reset_index(drop=True)
    exact["matched_alias"] = exact["job_title_clean"]
    exact["similarity"] = 1.0
    exact["second_role"] = pd.NA
    exact["second_alias"] = pd.NA
    exact["second_similarity"] = np.nan
    exact["margin"] = np.nan
    exact["classification_method"] = "exact_alias"
    return exact, titles[~matched.to_numpy()].reset_index(drop=True)


def classify_titles(titles, model, *, encode_batch_size=64, chunk_size=2000):
    """Classify unique cleaned titles: exact alias matches first, then embeddings.

    For small inputs. The main dataset's notebook runs the same steps with
    checkpoints, because it classifies about 470,000 titles.
    """
    titles = pd.Series(titles).drop_duplicates().reset_index(drop=True)
    aliases, _ = prepare_aliases()
    exact, remaining = exact_matches(titles, aliases)
    embeddings, roles, indices = encode_aliases(model, aliases, encode_batch_size)
    embedded = classify_titles_in_chunks(
        remaining, model, aliases, embeddings, roles, indices,
        encode_batch_size=encode_batch_size, chunk_size=chunk_size,
    )
    embedded["role_family"] = embedded["standardized_role"].map(ROLE_TO_FAMILY)
    return pd.concat([exact, embedded], ignore_index=True, sort=False)
