# llm/executor_opspec.py
"""
Central metadata registry for atomic ops.
Injected into server.py so the LLM knows argument names, required fields, and examples.
"""

ALL_OPS_META = {
    # ==========================
    # PLOTS
    # ==========================
    "plot_hist": {
        "description": "Histogram of a numeric column.",
        "args": {
            "table":  {"required": True,  "type": "table"},
            "column": {"required": True,  "type": "string"},
            "bins":   {"required": False, "type": "integer", "default": 30},
            "title":  {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {
                    "op": "plot_hist",
                    "args": {"table": "$participants", "column": "age", "bins": 30, "title": "Age distribution"},
                    "assign": "age_hist"
                }
            ],
            "returns": {"vars": ["age_hist"]}
        }
    },

    "plot_scatter": {
        "description": "Scatter plot of two numeric columns.",
        "args": {
            "table": {"required": True, "type": "table"},
            "x":     {"required": True, "type": "string"},
            "y":     {"required": True, "type": "string"},
            "title": {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {
                    "op": "plot_scatter",
                    "args": {"table": "$participants", "x": "age", "y": "performance_iq", "title": "IQ vs Age"},
                    "assign": "scatter_iq_age"
                }
            ],
            "returns": {"vars": ["scatter_iq_age"]}
        }
    },

    "plot_count": {
        "description": "Count bar plot of a categorical column.",
        "args": {
            "table":  {"required": True, "type": "table"},
            "column": {"required": True, "type": "string"},
            "title":  {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {
                    "op": "plot_count",
                    "args": {"table": "$participants", "column": "sex", "title": "Sex counts"},
                    "assign": "sex_counts"
                }
            ],
            "returns": {"vars": ["sex_counts"]}
        }
    },

    "plot_line": {
        "description": "Line plot of a numeric column over another column.",
        "args": {
            "table": {"required": True, "type": "table"},
            "x":     {"required": True, "type": "string"},
            "y":     {"required": True, "type": "string"},
            "title": {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {
                    "op": "plot_line",
                    "args": {"table": "$participants", "x": "timepoint", "y": "processing_speed", "title": "Processing speed over time"},
                    "assign": "ps_line"
                }
            ],
            "returns": {"vars": ["ps_line"]}
        }
    },

    # ==========================
    # DATAFRAME
    # ==========================
    "load_participants": {
        "description": "Load participants.tsv into a DataFrame.",
        "args": {},
        "example": {
            "plan": [
                {"op": "load_participants", "assign": "participants"},
                {"op": "head", "args": {"table": "$participants", "n": 8}, "assign": "p_head"}
            ],
            "returns": {"vars": ["p_head"]}
        }
    },

    "head": {
        "description": "Return first N rows of a table.",
        "args": {
            "table": {"required": True,  "type": "table"},
            "n":     {"required": False, "type": "integer", "default": 10},
        },
        "example": {
            "plan": [
                {"op": "head", "args": {"table": "$participants", "n": 5}, "assign": "preview"}
            ],
            "returns": {"vars": ["preview"]}
        }
    },

    "drop_na": {
        "description": "Drop NA rows.",
        "args": {
            "table": {"required": True, "type": "table"},
        },
        "example": {
            "plan": [
                {"op": "drop_na", "args": {"table": "$participants"}, "assign": "participants_clean"}
            ],
            "returns": {"vars": ["participants_clean"]}
        }
    },

    "select_columns": {
        "description": "Select subset of columns.",
        "args": {
            "table":   {"required": True,  "type": "table"},
            "columns": {"required": True, "type": "list[string]"},
        },
        "example": {
            "plan": [
                {"op": "select_columns", "args": {"table": "$participants", "columns": ["participant_id","age","sex"]}, "assign": "slim"}
            ],
            "returns": {"vars": ["slim"]}
        }
    },

    "filter_rows": {
        "description": "Filter rows by boolean mask.",
        "args": {
            "table": {"required": True, "type": "table"},
            "mask":  {"required": True, "type": "series[bool]"},
        },
        "example": {
            "plan": [
                {"op": "filter_rows", "args": {"table": "$participants", "mask": "$mask_age_ge_12"}, "assign": "older"}
            ]
        }
    },

    "groupby_agg": {
        "description": "Group by one or more columns and aggregate.",
        "args": {
            "table": {"required": True, "type": "table"},
            "by":    {"required": True, "type": "list[string]"},
            "agg":   {"required": True, "type": "dict"},
        },
        "example": {
            "plan": [
                {"op": "groupby_agg",
                 "args": {"table": "$participants", "by": ["sex"], "agg": {"age": "mean", "tiv_mm3": "mean"}},
                 "assign": "by_sex"}
            ],
            "returns": {"vars": ["by_sex"]}
        }
    },

    "count": {
        "description": "Count rows or non-null values in a column.",
        "args": {
            "table": {"required": True, "type": "table"},
            "column": {"required": False, "type": "string"}
        },
        "example": {
            "plan": [
                {"op": "count", "args": {"table": "$participants"}, "assign": "n_rows"}
            ],
            "returns": {"vars": ["n_rows"]}
        }
    },


    # ==========================
    # LOGIC
    # ==========================
    "eq": {"description": "Column == value",
           "args": {"series": {"required": True}, "value": {"required": True}},
           "example": {"plan": [{"op": "eq", "args": {"series": "$participants.sex", "value": "F"}, "assign": "mask_f"}]}},

    "ne": {"description": "Column != value",
           "args": {"series": {"required": True}, "value": {"required": True}}},

    "gt": {"description": "Column > value",
           "args": {"series": {"required": True}, "value": {"required": True}},
           "example": {"plan": [{"op": "gt", "args": {"series": "$participants.age", "value": 12}, "assign": "mask_age_ge_12"}]}},

    "lt": {"description": "Column < value",
           "args": {"series": {"required": True}, "value": {"required": True}}},

    "ge": {"description": "Column >= value",
           "args": {"series": {"required": True}, "value": {"required": True}}},

    "le": {"description": "Column <= value",
           "args": {"series": {"required": True}, "value": {"required": True}}},

    "op_and": {"description": "Logical AND",
               "args": {"a": {"required": True}, "b": {"required": True}}},

    "op_or":  {"description": "Logical OR",
               "args": {"a": {"required": True}, "b": {"required": True}}},

    "op_not": {"description": "Logical NOT",
               "args": {"a": {"required": True}}},

    # ==========================
    # SCALARS
    # ==========================
    "scalar_add": {
        "description": "Add two numeric scalars.",
        "args": {"a": {"required": True}, "b": {"required": True}},
        "example": {"plan": [{"op": "scalar_add", "args": {"a": 2, "b": 3}, "assign": "sum"}], "returns": {"vars": ["sum"]}}
    },

    "scalar_multiply": {
        "description": "Multiply two numeric scalars.",
        "args": {"a": {"required": True}, "b": {"required": True}}
    },

    # ==========================
    # BIDS / LINKS / CITATIONS
    # ==========================
    "bids_construct_path": {
        "description": "Construct relative BIDS-like path from entities and file attributes.",
        "args": {
            "entities": {"required": True, "type": "dict"},
            "dirname":  {"required": False, "type": "string"},
            "basename": {"required": False, "type": "string"},
            "ext":      {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {"op": "bids_construct_path",
                 "args": {"entities": {"sub": "001", "ses": "01", "suffix": "T1w"}, "dirname": "anat", "ext": ".nii.gz"},
                 "assign": "rel_t1"}
            ],
            "returns": {"vars": ["rel_t1"]}
        }
    },

    "make_bids_http_url": {
        "description": "Prefix relpath with BIDS_HTTP_BASE to produce a downloadable/previewable URL, returning a citation.",
        "args": {
            "relpath": {"required": True, "type": "string"},
            "label":   {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {"op": "bids_construct_path",
                 "args": {"entities": {"sub": "001", "ses": "01", "suffix": "T1w"}, "dirname": "anat", "ext": ".nii.gz"},
                 "assign": "rel"},
                {"op": "make_bids_http_url", "args": {"relpath": "$rel.relpath", "label": "T1w NIfTI"}, "assign": "t1_url"}
            ],
            "returns": {"vars": ["t1_url"]}
        }
    },

    "make_mriqc_url": {
        "description": "Build an MRIQC subject-level HTML report URL and add a citation.",
        "args": {
            "sub":   {"required": True,  "type": "string"},
            "ses":   {"required": False, "type": "string"},
            "suffix":{"required": False, "type": "string", "default": "T1w"},
        },
        "example": {
            "plan": [
                {"op": "make_mriqc_url", "args": {"sub": "001", "ses": "01", "suffix": "T1w"}, "assign": "mriqc"}
            ],
            "returns": {"vars": ["mriqc"]}
        }
    },

    "make_fmriprep_report_url": {
        "description": "Build an fMRIPrep HTML report URL (sub[/ses].html) and add a citation.",
        "args": {
            "sub": {"required": True,  "type": "string"},
            "ses": {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {"op": "make_fmriprep_report_url", "args": {"sub": "001", "ses": "01"}, "assign": "fprep"}
            ],
            "returns": {"vars": ["fprep"]}
        }
    },

    "make_dash_deeplink": {
        "description": "Build a deep-link into the Dash UI with optional query params and add a citation.",
        "args": {
            "route": {"required": True, "type": "string"},
            "query": {"required": False, "type": "dict"},
            "label": {"required": False, "type": "string"},
        },
        "example": {
            "plan": [
                {"op": "make_dash_deeplink", "args": {"route": "/assistant_sandbox", "query": {"sub": "001", "ses": "01"}, "label": "Open Assistant Sandbox for sub-001/ses-01"}, "assign": "deeplink"}
            ],
            "returns": {"vars": ["deeplink"]}
        }
    },
}

# Flattened list if you still want it:
ALL_OPS = sorted(ALL_OPS_META.keys())
