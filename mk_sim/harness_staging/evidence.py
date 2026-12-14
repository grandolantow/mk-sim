from .contracts import digest, require, schema, validate
from .fixture_wheel import read, observe
from .reflection import reflect


def replay(case, baseline, provider):
    problem, prior = read(case, "problem"), read(case, "historical_prior")
    prediction = provider.predict(problem, prior, baseline)
    snapshot = dict(episode=case, problem=problem, historical_prior=prior,
                    prediction=prediction)
    freeze = digest(snapshot)
    observation = observe(snapshot, freeze)
    result = dict(snapshot, freeze_sha256=freeze, observation=observation,
                  reflection=reflect(snapshot, observation))
    validate(result, schema("episode"))
    return result


def verify(record):
    snapshot = {k: record[k] for k in ("episode", "problem", "historical_prior", "prediction")}
    require(digest(snapshot) == record["freeze_sha256"], "prediction changed")
    require(record["prediction"]["supplied_historical_prior"] == record["historical_prior"],
            "hindsight prior mismatch")
    require(record["prediction"]["grade"] == "RETROSPECTIVE_RECONSTRUCTION",
            "retrospective only")
