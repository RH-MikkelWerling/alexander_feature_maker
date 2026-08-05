#%%
from helpers.sql_helper import *
from helpers.processing_helper import *
from datetime import timedelta
import math
import pandas as pd
from functions import *
from timeseriesflattener.aggregators import (
    MaxAggregator,
    MinAggregator
)

import os

os.environ["POLARS_MAX_THREADS"] = "1"
#%%
# cll, MM, lymfomer
# ud fra RKKP
#%%
IMPORT_PUBLIC
#%% CLL cleaning
CLL = load_data_from_table("RKKP_CLL_CLEAN")
#%%
CLL = CLL[CLL["age"]>= 18]

days_after_last_Treat = 365
days_after_second_line = 730

columns = [
    "patientid","sex", "age","date_diagnosis","date_death","date_treatment_1st_line", "date_treatment_end", "date_treatment_2nd_line", 
        ]

CLL = CLL[columns]

CLL = CLL[CLL["date_treatment_1st_line"].notna()]

CLL["date_treatment_2nd_line"] = pd.to_datetime(CLL["date_treatment_2nd_line"], errors="coerce")

CLL["date_treatment_2nd_end"] = CLL["date_treatment_2nd_line"] + pd.DateOffset(days = days_after_second_line) 

CLL["disjoint_treatment"] = pd.notna(CLL["date_treatment_2nd_end"])
#%% DAMYDA
DAMYDA = load_data_from_table("RKKP_DaMyDa_CLEAN")
#%%
DAMYDA = DAMYDA[DAMYDA["sex"].notna()]

subtypes_to_remove = ["DC902", "DD472", "DC903"]


DAMYDA["age"] = np.floor(DAMYDA["age_diagnosis"])

DAMYDA = DAMYDA[~DAMYDA["subtype"].isin(subtypes_to_remove)]

columns_DAMYDA = [
    "patientid","sex","age","date_diagnosis","date_death","date_treatment_1st_line_start", "date_treatment_1st_line_end", "date_treatment_2nd_line_start", "bortezomib_treatment_1st_line", 
    "bortezomib_treatment_2nd_line", "lenalidomide_treatment_1st_line", "lenalidomide_treatment_2nd_line", "cyclophosphamide_treatment_1st_line", 
    "cyclophosphamide_treatment_2nd_line", "daratumumab_treatment_1st_line", "daratumumab_treatment_2nd_line","melphalan_treatment_1st_line", 
    "melphalan_treatment_2nd_line","auto_stem_cell_treatment_1st_line", "auto_stem_cell_treatment_2nd_line", 
    ]

DAMYDA = DAMYDA[columns_DAMYDA]

DAMYDA = DAMYDA[DAMYDA["date_treatment_1st_line_start"].notna()]

first_line_cols = [
    "bortezomib_treatment_1st_line", "lenalidomide_treatment_1st_line", "cyclophosphamide_treatment_1st_line", "daratumumab_treatment_1st_line",
    "melphalan_treatment_1st_line", "auto_stem_cell_treatment_1st_line",
]

second_line_cols = [
    "bortezomib_treatment_2nd_line", "lenalidomide_treatment_2nd_line", "cyclophosphamide_treatment_2nd_line", "daratumumab_treatment_2nd_line",
    "melphalan_treatment_2nd_line","auto_stem_cell_treatment_2nd_line"
]

DAMYDA["correct_treatment_1st_line"] = (
    DAMYDA[first_line_cols]
    .eq("Yes")
    .any(axis=1)
)

DAMYDA["correct_treatment_2nd_line"] = (
    DAMYDA[second_line_cols]
    .eq("Yes")
    .any(axis=1)
)

cutoff_date = pd.Timestamp("2025-12-31")  # replace with your study end date

date_cols = [
    "date_treatment_1st_line_start",
    "date_treatment_2nd_line_start",
]

DAMYDA[date_cols] = DAMYDA[date_cols].apply(
    pd.to_datetime,
    errors="coerce"
)

# Include patients where the treatment of interest occurs
# in either first-line or second-line treatment
mask = (
    DAMYDA["correct_treatment_1st_line"]
    | DAMYDA["correct_treatment_2nd_line"]
)

DAMYDA_Treatment = DAMYDA.loc[
    mask,
    [
        "patientid",
        "sex",
        "age",
        "date_diagnosis",
        "date_death",
        "correct_treatment_1st_line",
        "correct_treatment_2nd_line",
        "date_treatment_1st_line_start",
        "date_treatment_2nd_line_start",
    ]
].copy()

# Use first-line start when first line is relevant.
# Otherwise use second-line start.
DAMYDA_Treatment["treatment_start"] = np.where(
    DAMYDA_Treatment["correct_treatment_1st_line"],
    DAMYDA_Treatment["date_treatment_1st_line_start"],
    DAMYDA_Treatment["date_treatment_2nd_line_start"],
)

DAMYDA_Treatment["treatment_start"] = pd.to_datetime(
    DAMYDA_Treatment["treatment_start"],
    errors="coerce"
)

DAMYDA_Treatment["treatment_end"] = cutoff_date

# Keep only the final required columns
DAMYDA_Treatment = DAMYDA_Treatment[
    ["patientid","sex", "age", "date_diagnosis","date_death","treatment_start", "treatment_end"]
].copy()

# Remove patients with missing start dates or dates after study end
DAMYDA_Treatment = DAMYDA_Treatment[
    DAMYDA_Treatment["treatment_start"].notna()
    & (
        DAMYDA_Treatment["treatment_start"]
        <= DAMYDA_Treatment["treatment_end"]
    )
].copy()
#%% Lymphoma

def add_months(date, months):
    """Add a number of months to a date, preserving missing values."""
    if pd.notna(date):
        return date + pd.DateOffset(months=months)

    return pd.NaT


def has_valid_treatment(treatment):
    """Check whether a treatment tuple contains at least one non-missing value."""
    return any(pd.notna(value) for value in treatment)


def has_valid_second_line_treatment(treatment):
    """
    Check whether the second-line treatment contains at least one treatment
    included in SECOND_LINE_CHEMO_LIST.
    """
    return any(
        treatment_name in SECOND_LINE_CHEMO_LIST
        for treatment_name in treatment
        if pd.notna(treatment_name)
    )


def calculate_dates(row):
    inclusion_date = pd.NaT
    exclusion_date = pd.NaT

    first_line_treatment = row["First_Line_Treatment"]
    second_line_treatment = row["Second_Line_Treatment"]

    first_line_start = row["date_chemo_start_1st_line"]
    first_line_end = row["date_chemo_end_1st_line"]

    second_line_start = row["date_chemo_start_2nd_line"]
    second_line_end = row["date_chemo_end_2nd_line"]

    # Patient received a first-line treatment
    if has_valid_treatment(first_line_treatment):

        inclusion_date = first_line_start
        exclusion_date = add_months(first_line_end, 12)

        # Check whether second-line treatment started within the
        # first-line observation period
        if (
            pd.notna(second_line_start)
            and pd.notna(exclusion_date)
            and second_line_start < exclusion_date
        ):
            # Extend follow-up when the second-line treatment is eligible
            if has_valid_second_line_treatment(second_line_treatment):
                exclusion_date = add_months(second_line_end, 12)

            # Otherwise censor at the start of second-line treatment
            else:
                exclusion_date = second_line_start

    # No first-line treatment, but patient received second-line treatment
    elif has_valid_treatment(second_line_treatment):

        if has_valid_second_line_treatment(second_line_treatment):
            inclusion_date = second_line_start
            exclusion_date = add_months(second_line_end, 12)

        else:
            exclusion_date = second_line_start

    # If the second-line end date is missing, use second-line start + 12 months
    if (
        pd.isna(second_line_end)
        and pd.notna(second_line_start)
        and has_valid_second_line_treatment(second_line_treatment)
    ):
        exclusion_date = add_months(second_line_start, 12)

    # Censor at death when death occurs during the observation period
    if (
        pd.notna(row["date_death"])
        and pd.notna(inclusion_date)
        and pd.notna(exclusion_date)
        and inclusion_date <= row["date_death"] <= exclusion_date
    ):
        exclusion_date = row["date_death"]

    return pd.Series(
        {
            "inclusion_date": inclusion_date,
            "exclusion_date": exclusion_date,
        }
    )


def check_relapse(row):
    """
    Identify patients whose second-line treatment occurs outside the
    first-line observation period.
    """
    first_line_treatment = row["First_Line_Treatment"]
    second_line_treatment = row["Second_Line_Treatment"]

    if (
        has_valid_treatment(first_line_treatment)
        and has_valid_treatment(second_line_treatment)
    ):
        first_line_period_end = add_months(
            row["date_chemo_end_1st_line"],
            12,
        )

        second_line_start = row["date_chemo_start_2nd_line"]

        if (
            pd.notna(second_line_start)
            and pd.notna(first_line_period_end)
            and second_line_start > first_line_period_end
        ):
            return True

    return False


def calculate_relapse_exclusion_date(row):
    """
    Calculate the exclusion date for a separate second-line observation
    period.
    """
    second_line_end = row["date_chemo_end_2nd_line"]
    second_line_start = row["date_chemo_start_2nd_line"]

    # Use end date + 12 months when the end date is available
    if pd.notna(second_line_end):
        relapse_exclusion_date = add_months(second_line_end, 12)

    # Otherwise use start date + 12 months
    else:
        relapse_exclusion_date = add_months(second_line_start, 12)

    # Censor at death when death occurs earlier
    if (
        pd.notna(row["date_death"])
        and pd.notna(relapse_exclusion_date)
        and row["date_death"] <= relapse_exclusion_date
    ):
        return row["date_death"]

    return relapse_exclusion_date

LYFO = load_data_from_table("RKKP_LYFO_CLEAN")
#%%
LYFO = LYFO[LYFO["age_diagnosis"] >= 18]

columns_LYFO = [
    "patientid", "sex","age_diagnosis","date_diagnosis","date_death","chemo_regime_1_type_1st_line", "chemo_regime_2_type_1st_line", "chemo_regime_3_type_1st_line","date_chemo_start_1st_line", 
    "date_chemo_end_1st_line", "immunotherapy_type_1st_line","date_immuno_start_1st_line", "date_immuno_end_1st_line",
    "chemo_regime_1_type_2nd_line","chemo_regime_2_type_2nd_line", "chemo_regime_3_type_2nd_line",
    "date_chemo_start_2nd_line", "date_chemo_end_2nd_line", "immunotherapy_type_2nd_line","date_immuno_start_2nd_line", "date_immuno_end_2nd_line",
]

LYFO = LYFO[columns_LYFO]

CHEMO_REGIME_LIST = ["chop", "abvd", "beacopp", "cvp", "bendamustin", "choep", "maxichop", "minichop", "ceop"]
SECOND_LINE_CHEMO_LIST = [
    "chop", "abvd", "beacopp", "cvp", "bendamustin", "choep", "maxichop", "minichop", "ceop", 
    "ice", "cop", "gemcitabin", "cns_matrix", "dhap", "bfm", "hdmtx", "gdp", "lenalidomid", "hdarac", "pixantrone", "gnd", "gemox", "cnsbonn",
    "cns_mvp", "cyclofosfamid", "etoposid", "beam"
            ]

FIRST_LINE_TREATMENT_COLUMNS = [
    "chemo_regime_1_type_1st_line",
    "chemo_regime_2_type_1st_line",
    "chemo_regime_3_type_1st_line",
    "immunotherapy_type_1st_line",
]

SECOND_LINE_TREATMENT_COLUMNS = [
    "chemo_regime_1_type_2nd_line",
    "chemo_regime_2_type_2nd_line",
    "chemo_regime_3_type_2nd_line",
    "immunotherapy_type_2nd_line",
]


# Ensure the date columns are datetime
date_columns = [
    "date_chemo_start_1st_line",
    "date_chemo_end_1st_line",
    "date_immuno_start_1st_line",
    "date_immuno_end_1st_line",
    "date_chemo_start_2nd_line",
    "date_chemo_end_2nd_line",
    "date_immuno_start_2nd_line",
    "date_immuno_end_2nd_line",
    "date_death",
]

for column in date_columns:
    if column in LYFO.columns:
        LYFO[column] = pd.to_datetime(LYFO[column], errors="coerce")

#%%
# Create treatment tuples from the relevant treatment columns
LYFO["First_Line_Treatment"] = LYFO[
    FIRST_LINE_TREATMENT_COLUMNS
].apply(tuple, axis=1)

LYFO["Second_Line_Treatment"] = LYFO[
    SECOND_LINE_TREATMENT_COLUMNS
].apply(tuple, axis=1)


LYFO[["inclusion_date", "exclusion_date"]] = LYFO.apply(
    calculate_dates,
    axis=1,
)

LYFO["relapse_outside_observation_period"] = LYFO.apply(
    check_relapse,
    axis=1,
)

LYFO["relapse_exclusion_date"] = LYFO.apply(
    calculate_relapse_exclusion_date,
    axis=1,
)

filtered_df = LYFO[
    LYFO["First_Line_Treatment"].apply(
        lambda x: any(treatment in CHEMO_REGIME_LIST for treatment in x if pd.notna(treatment))
    ) | LYFO["First_Line_Treatment"].apply(
        lambda x: all(pd.isna(item) for item in x)
    ) & LYFO["Second_Line_Treatment"].apply(
        lambda x: any(treatment in CHEMO_REGIME_LIST for treatment in x if pd.notna(treatment))
    )
]
#%%
filtered_df =filtered_df[~filtered_df[["inclusion_date", "exclusion_date"]].isna().all(axis=1)]

missing_exclusion_date = filtered_df["exclusion_date"].isna()

filtered_df.loc[missing_exclusion_date, "exclusion_date"] = filtered_df.loc[missing_exclusion_date, "inclusion_date"].apply(add_months, months = 12)

for index, row in filtered_df[missing_exclusion_date].iterrows():
    if pd.notna(row["date_death"]) and row["date_death"] >= row["inclusion_date"] and row["date_death"] <= row["exclusion_date"]:
        filtered_df.loc[index, "exclusion_date"] = row["date_death"] 

patient_inclusion_exclusion = filtered_df.copy()

patient_inclusion_exclusion["relapse_inclusion_date"] = patient_inclusion_exclusion["date_chemo_start_2nd_line"]
patient_inclusion_exclusion["relapse_exclusion_date"] = patient_inclusion_exclusion.apply(calculate_relapse_exclusion_date, axis = 1)

patient_inclusion_exclusion.loc[
    patient_inclusion_exclusion["relapse_exclusion_date"].isna(), "relapse_exclusion_date"
] = patient_inclusion_exclusion["relapse_exclusion_date"] + pd.DateOffset(days = 365)

#%%
inclusion_exclusion = pd.DataFrame()

inclusion_exclusion[[
    "patientid",
    "sex",
    "age",
    "date_diagnosis",
    "date_death",
    "First_line_start",
    "First_line_end",
    "Second_line_start",
    "Second_line_end",
    "Disjoint_treatment",


]] = patient_inclusion_exclusion[[
    "patientid",
    "sex",
    "age_diagnosis",
    "date_diagnosis",
    "date_death",
    "inclusion_date",
    "exclusion_date",
    "relapse_inclusion_date",
    "relapse_exclusion_date",
    "relapse_outside_observation_period",
]]
#%%
CLL_TABLE = CLL.copy().reset_index(drop = True)
CLL_TABLE = CLL_TABLE.rename(columns = {
    "date_treatment_1st_line":"First_line_start",
    "date_treatment_end": "First_line_end",
    "date_treatment_2nd_line":"Second_line_start",
    "date_treatment_2nd_end": "Second_line_end",
    "disjoint_treatment": "Disjoint_treatment"
})

CLL_TABLE["cancer"] = "cll"

DAMYDA_TABLE = DAMYDA_Treatment.copy().reset_index(drop = True)
DAMYDA_TABLE = DAMYDA_TABLE.rename(columns = {
    "treatment_start": "First_line_start",
    "treatment_end":"First_line_end"
})
DAMYDA_TABLE["cancer"] = "mm"

LYFO_TABLE = inclusion_exclusion.copy().reset_index(drop = True)    
LYFO_TABLE["cancer"]= "lyfo"

WIDE_DATA_TREATMENT = pd.concat(
    [CLL_TABLE, DAMYDA_TABLE, LYFO_TABLE],
    ignore_index = True
)
WIDE_DATA_TREATMENT["date_diagnosis"] = pd.to_datetime(WIDE_DATA_TREATMENT["date_diagnosis"],
    errors="coerce")

df_first_diagnosis = (
    WIDE_DATA_TREATMENT.sort_values(by = ["patientid", "date_diagnosis"])
    .drop_duplicates(subset="patientid", keep="first")
    .reset_index(drop=True)
)
#%%
DIAG = load_data_from_table("SDS_kontakter")
#%%
DIAG = DIAG[["patientid", "dato_start", "dato_slut", "aktionsdiagnose"]]

DIAG["len_stay"] = (DIAG["dato_slut"] - DIAG["dato_start"]).dt.days

from helper import INFECTION_LIST
#%%
def merge_infections(dataframe):

    dataframe = dataframe.sort_values(by=["patientid", "dato_start", "dato_slut"], ascending=[True, True, True])
    dataframe[["dato_start_previous","dato_slut_previous", "patientid_previous"]] = dataframe[["dato_start","dato_slut", "patientid"]].shift(-1)

    indices_to_fix = dataframe[(dataframe["dato_slut"] == dataframe["dato_start_previous"]) & (dataframe["patientid"] == dataframe["patientid_previous"])]

    dataframe[["dato_start_previous","dato_slut_previous", "patientid_previous"]] = dataframe[["dato_start","dato_slut", "patientid"]].shift(1)

    indices_to_remove = dataframe[(dataframe["dato_slut_previous"] == dataframe["dato_start"]) & (dataframe["patientid"] == dataframe["patientid_previous"])]

    indices_to_fix["dato_slut"] = indices_to_fix["dato_slut_previous"]

    dataframe.loc[indices_to_fix.index, "dato_slut"] = indices_to_fix["dato_slut"]

    dataframe = dataframe.drop(indices_to_remove.index, axis = 0)

    dataframe = dataframe.drop(["dato_start_previous", "dato_slut_previous", "patientid_previous"], axis = 1)

    return dataframe, indices_to_remove
#%%
#%%
INFECTIONS = DIAG[DIAG["aktionsdiagnose"].isin(INFECTION_LIST)]
INFECTIONS = INFECTIONS[INFECTIONS["len_stay"] >= 2]
INFECTIONS = INFECTIONS[INFECTIONS["len_stay"] <= 30]
#%%
admissions = load_data_from_table("SDS_t_adm")
admissions = admissions.rename(columns = {
    "d_inddto":"dato_start",
    "d_uddto":"dato_slut",
    "c_adiag": "aktionsdiagnose",
    "v_indtime":"len_stay"
})

admissions = admissions[["patientid", "dato_start", "dato_slut", "aktionsdiagnose", "len_stay"]]

ADMISSIONS_INFECTIONS = admissions[admissions["aktionsdiagnose"].isin(INFECTION_LIST)]
ADMISSIONS_INFECTIONS = ADMISSIONS_INFECTIONS[ADMISSIONS_INFECTIONS["len_stay"] >= 2]
ADMISSIONS_INFECTIONS = ADMISSIONS_INFECTIONS[ADMISSIONS_INFECTIONS["len_stay"] <= 30]
#%%
ALL_INFECTIONS = pd.concat(
    [INFECTIONS, ADMISSIONS_INFECTIONS],
    ignore_index = True,
    sort = False
)

ALL_INFECTIONS_MERGED, removed_indices = merge_infections(ALL_INFECTIONS)
#%%
ALL_INFECTIONS_MERGED["len_stay"] = (ALL_INFECTIONS_MERGED["dato_slut"] - ALL_INFECTIONS_MERGED["dato_start"]).dt.days
ALL_INFECTIONS_MERGED = ALL_INFECTIONS_MERGED[ALL_INFECTIONS_MERGED["len_stay"] <= 30]
#%%
IRH_first = ALL_INFECTIONS_MERGED.merge(WIDE_DATA_TREATMENT[["First_line_start", "First_line_end", "patientid"]], on ="patientid", how = "left")

IRH_first = IRH_first[IRH_first["dato_start"] >= IRH_first["First_line_start"]]
IRH_first = IRH_first[IRH_first["dato_slut"] <= IRH_first["First_line_end"]]

IRH_second = ALL_INFECTIONS_MERGED.merge(WIDE_DATA_TREATMENT[["Second_line_start", "Second_line_end", "patientid"]], on ="patientid", how = "left")

IRH_second = IRH_second[IRH_second["dato_start"] >= IRH_second["Second_line_start"]]
IRH_second = IRH_second[IRH_second["dato_slut"] <= IRH_second["Second_line_end"]]
#%%
IRH_ALL = pd.concat([IRH_first, IRH_second])
#%%
vitals = load_data_from_table("SP_VitaleVaerdier")

IRH_ALL_FINAL = pd.merge(IRH_ALL, WIDE_DATA_TREATMENT[["patientid","cancer"]], on = "patientid")

IRH_ALL_FINAL = IRH_ALL_FINAL[IRH_ALL_FINAL["patientid"].isin(vitals["patientid"].unique())]
#%%
IRH_ALL_FINAL = IRH_ALL_FINAL.drop(columns=["First_line_start", "First_line_end", "Second_line_start", "Second_line_end"])
#%%
occurences,_ = datasets_for_each_occurence(IRH_ALL_FINAL, "dato_start")
#%%
"""
generating the outcomes

"""
sep = pd.read_csv("/ngc/people/alefug_r/alexander_folder/data/qSOFA.csv")
sep_outcome = pd.merge(pd.concat(occurences), sep, on = "patientid")
sep_outcome = sep_outcome[(sep_outcome["Date_qSOFA"] >= sep_outcome["dato_start"]) & (sep_outcome["Date_qSOFA"] <= sep_outcome["dato_slut"])]
sep_outcome["target_sep"] = 0
sep_outcome.loc[sep_outcome["qSOFA"] >= 2, "target_sep"] = 1
sep_outcome = sep_outcome[sep_outcome["target_sep"] == 1]
sep_outcome.reset_index(drop = True, inplace = True)
#%%
death_during_hosp = pd.concat(occurences).copy()
death_during_hosp = pd.merge(death_during_hosp, WIDE_DATA_TREATMENT[["patientid", "date_death"]],on = "patientid")
#%%
death_during_hosp["date_death"] = pd.to_datetime(death_during_hosp["date_death"])
death_during_hosp["dato_start"] = pd.to_datetime(death_during_hosp["dato_start"])
death_during_hosp["dato_slut"] = pd.to_datetime(death_during_hosp["dato_slut"])
#%%
death_during_hosp["death_during_hosp"] = death_during_hosp.apply(check_dates, axis = 1)


#%% ICU
PROC = load_data_from_table("SDS_procedurer_andre")
kontakter = load_data_from_table("SDS_kontakter")
#%%
PROC = PROC[PROC["dw_ek_forloeb"].notna()]
PROC = PROC[~(PROC["dw_ek_forloeb"] == "dw_ek_forloeb")] 
kontakter = kontakter[kontakter["dw_ek_forloeb"].notna()]
kontakter["dw_ek_forloeb"] = pd.to_numeric(kontakter["dw_ek_forloeb"]).astype("int64")
PROC["dw_ek_forloeb"] = pd.to_numeric(PROC["dw_ek_forloeb"]).astype("int64")
#%%
PROC = pd.merge(PROC,kontakter[["dw_ek_forloeb", "patientid"]], on = "dw_ek_forloeb", how = "left")

ICU = PROC[PROC["procedurekode"] == "NABE"]
ICU = ICU.rename(columns = {
    "dato_start":"ICU_start",
    "dato_slut":"ICU_slut" 
})
#%%

ICU_inf = pd.merge(pd.concat(occurences), ICU, on = "patientid")
ICU_inf = ICU_inf[(ICU_inf["ICU_start"] > ICU_inf["dato_start"]) & (ICU_inf["ICU_start"] <= ICU_inf["dato_slut"])]

#%%
provesvar_1 = load_data_from_table("SP_Bloddyrkning_del1")
provesvar_2 = load_data_from_table("SP_Bloddyrkning_del2")

microbiology = pd.concat([provesvar_1, provesvar_2])

microbiology = microbiology[microbiology["type"].notna()]
BLOD = microbiology[microbiology["type"].str.contains("Bloddyrkning", case = False)]

BLOD_POSITIVE = BLOD[BLOD["komponentnavn"] == "Dyrkning med fund"] 

BC_during_hosp = pd.merge(pd.concat(occurences), BLOD_POSITIVE, on = "patientid")
BC_during_hosp = BC_during_hosp[
    (BC_during_hosp["prøvesvarstidspunkt"] > BC_during_hosp["dato_start"]) &
    (BC_during_hosp["prøvesvarstidspunkt"] <= BC_during_hosp["dato_slut"])
]
BC_during_hosp["Positiv"] = 1
#%%
from feature_maker_old import *
from feature_specs import feature_spec
LONG_DATA = pd.read_csv("/ngc/people/alefug_r/alexander_folder/data/LONG_DATA.csv", index_col= 0 )
WIDE_DATA = WIDE_DATA_TREATMENT[WIDE_DATA_TREATMENT["patientid"].isin(IRH_ALL_FINAL["patientid"])]
#%%

LONG_DATA.loc[LONG_DATA["variable_code"] == "Bevidsthedsniveau", "value"] = 1

LONG_DATA["value"] = pd.to_numeric(LONG_DATA["value"], errors="coerce")

LONG_DATA = LONG_DATA[LONG_DATA["value"].notna()]
LONG_DATA["timestamp"] = pd.to_datetime(LONG_DATA["timestamp"])
LONG_DATA["variable_code"] = LONG_DATA["variable_code"].astype("str")
LONG_DATA["data_source"] = LONG_DATA["data_source"].astype("str")
# %%
feature_maker = FeatureMaker(
    long_data = LONG_DATA,
    wide_data= WIDE_DATA_TREATMENT,
    entity_id_col_name="patientid"
)
# %%
static_predictors = [
    x for x in feature_maker.wide_data.columns
]
#%%
for static_predictor in static_predictors:
    static_predictor_specification = {
        "data_source":"RKKP",
        "value_column":static_predictor,
        "fallback":-1,
        "feature_base_name":f"RKKP_{static_predictor}"
    }
#%%
for feature_specs in feature_spec:
    feature_maker.add_features_given_ratio(
        data_source = feature_specs.get("data_source"),
        agg_funcs = feature_specs.get("agg_funcs"),
        lookbacks = feature_specs.get("lookbacks"),
        proportion = feature_specs.get("proportion"),
    )
#%%
feature_maker.add_outcome_from_adjunkt_data(death_during_hosp, "dato_start", "death_during_hosp", [dt.timedelta(3*365)], [MinAggregator()])
#feature_maker.add_outcome_from_adjunkt_data_unique_lookahead(BC_during_hosp, "dato_start", "Positiv", "len_stay", [MaxAggregator()])
#feature_maker.add_outcome_from_adjunkt_data_unique_lookahead(sep_outcome, "dato_start", "target_sep", "len_stay",[MaxAggregator()])
#%%
feature_matrix = []
for i in occurences:
    feature_maker.specify_prediction_time_from_long_format(i , date_column = "dato_start")
    feature_matrix_temp = feature_maker.create_feature_matrix(None)

    feature_matrix.append(feature_matrix_temp)

feature_matrix = pd.concat(feature_matrix)
# %%
