"""Calendar inputs from the scheduled time: the serving copy of Project 1's add_calendar_features.

Copied verbatim from Project 1 (the pulse repo) at commit 89c2c06, src/make_splits.py lines 36-40.
Training derived hour and day_of_week from the scheduled Boston wall-clock timestamp (so a
00:30 trip on Monday's service date counts as Tuesday, hour 0); this is that same code.
Do not edit here: change it in Project 1 first, then copy it again.
"""

def add_calendar_features(df):
    df["day_of_week"] = df["scheduled"].dt.day_of_week.astype("int8")  # Monday = 0
    df["hour"] = df["scheduled"].dt.hour.astype("int8")
    df["minute_of_day"] = (df["scheduled"].dt.hour * 60 + df["scheduled"].dt.minute).astype("int16")
    return df
