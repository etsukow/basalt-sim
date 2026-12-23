"""Evaluate decode speed against separate observations, preserving token weights."""
from math import ceil
from statistics import mean

from .core import fields, number, require


def evaluate(prediction, observations, fallback=False):
    require(type(observations) is list and observations, "empty validation set")
    errors, unseen, rows = [], set(), []
    total = observed = predicted = 0
    for obs in observations:
        fields(obs, "case tokens decode_s")
        name = obs["case"]
        tokens = number(obs["tokens"], integer=True, positive=True)
        seconds = number(obs["decode_s"], positive=True)
        if name not in prediction["cases"]:
            require(fallback, f"unseen case {name}")
            unseen.add(name)
        rate = prediction["cases"].get(name, prediction)["tok_s"]
        actual = tokens / seconds
        err = 100 * (rate/actual-1)
        errors.append(abs(err))
        total += tokens
        observed += seconds
        predicted += tokens / rate
        rows.append(dict(case=name, predicted=rate, measured=actual, error_pct=err))
    return dict(n=len(rows), tokens=total, predicted_tok_s=total/predicted, measured_tok_s=total/observed,
                bias_pct=100*(observed/predicted-1), mape_pct=mean(errors),
                p95_abs_pct=sorted(errors)[ceil(.95*len(errors))-1],
                fallback_cases=sorted(unseen), rows=rows)
