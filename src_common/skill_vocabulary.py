"""Terms excluded from the skill vocabulary (see docs/GLOSSARY.md, "Non-skill term").

This is the only list of non-skill terms. Preprocessing removes them from the
skill baskets, and the PCY stage removes them again in case it reads an older
classified dataset.
"""

BENEFITS = {
    "401(k) plan", "401k retirement plan", "401k retirement savings plan",
    "dental", "dental benefits", "dental coverage", "dental insurance",
    "employee assistance program", "employee stock purchase plan",
    "guaranteed hours", "health insurance", "holiday pay",
    "identity theft protection", "life insurance", "longterm disability",
    "medical benefits", "medical coverage", "medical insurance",
    "paid time off", "paid vacation", "professional development",
    "referral bonus", "referral bonuses", "shortterm disability",
    "tuition reimbursement", "vision", "vision benefits", "vision coverage",
    "vision insurance", "weekly pay",
}

EDUCATION = {
    "bachelor's degree", "high school diploma", "high school diploma or ged",
    "high school diploma or equivalent",
}

# Occupation names would repeat the role label they are meant to explain.
OCCUPATIONS = {
    "nurse practitioner", "physician", "physician assistant",
    "registered nurse", "rn", "travel nursing",
}

# Hiring-process and job-board terms.
OTHER = {
    "background check", "confidentiality", "credentials", "cv",
    "drug screening", "email alerts", "equal opportunity employer",
    "job search", "professional profile",
}

NON_SKILLS = frozenset(BENEFITS | EDUCATION | OCCUPATIONS | OTHER)
