# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the dataset, environment and file commands print, from Arena's replies."""

from __future__ import annotations

from collections.abc import Iterable

from agilerl.formatting import count, moment, per_mtok, status, whole, yes
from agilerl.output import Columns, Lines


def dataset_status(dataset: dict) -> str:
    """A dataset's phase, with how far an unfinished one is.

    :param dataset: Arena's ``DatasetView``.
    :return: Such as ``Validating: Replacing personal data with tags: 1,015 of 15,806 rows``.
    """
    phase = status(dataset["phase"])
    if dataset["phase"] not in ("Importing", "Validating"):
        return phase
    ready = (c["message"] for c in dataset["conditions"] if c["type"] == "Ready")
    progress = next(ready, None)
    return f"{phase}: {progress}" if progress else phase


DATASET_COLUMNS: Columns = {
    "Name": lambda dataset: dataset["name"],
    "Kind": lambda dataset: dataset["kind"],
    "Status": dataset_status,
    "Rows": lambda dataset: count(dataset["rowCount"]),
}


def dataset_lines(dataset: dict, skipped_command: str) -> Lines:
    """A dataset's name, state and rows.

    :param dataset: Arena's ``DatasetView``.
    :param skipped_command: The command that downloads its skipped rows.
    :return: The lines.
    """
    problems = [
        condition["message"]
        for condition in dataset["conditions"]
        if condition["status"] == "False"
    ]
    skipped = dataset["metadata"].get("skippedRowCount")
    return [
        ("Name", dataset["name"]),
        ("Kind", dataset["kind"]),
        ("Status", dataset_status(dataset)),
        ("Problem", " ".join(problems) if dataset["phase"] == "Failed" else None),
        ("Rows", count(dataset["rowCount"])),
        ("Held out", count(dataset["heldOutRowCount"])),
        (
            "Skipped rows",
            f"{count(skipped)} ({skipped_command})" if skipped else None,
        ),
    ]


def shared_with(item: dict, names: dict[str, str]) -> str:
    """The agents a dataset or environment is shared with.

    :param item: The item, with its ``sharedWith`` links.
    :param names: Agent names by id; an agent not in it shows its id.
    :return: Their names.
    """
    return ", ".join(
        names.get(link["agentId"], link["agentId"]) for link in item["sharedWith"]
    )


def held_out_text(version: dict) -> str:
    """How much a dataset version holds out: its fraction, then its rows, or a traces dataset's sessions.

    :param version: Arena's ``DatasetVersionView``.
    :return: ``20%, about 81 rows``.
    """
    fraction = f"{version['heldOutFraction'] * 100:g}%"
    if version["heldOutRows"] is None:
        return fraction
    about = "about " if version["heldOutRowsEstimated"] else ""
    unit = "rows" if version["sessions"] is None else "sessions"
    return f"{fraction}, {about}{count(version['heldOutRows'])} {unit}"


def session_split_text(split: dict | None) -> str:
    """A version's session split as one table cell.

    :param split: The version's ``sessions``, or ``None``.
    :return: Its text.
    """
    if split is None:
        return ""
    return (
        f"{count(split['total'])} (about {count(split['training'])} training, "
        f"{count(split['heldOut'])} held out)"
    )


DATASET_VERSION_COLUMNS: Columns = {
    "Version": lambda version: version["reference"],
    "Current": lambda version: yes(version["isCurrent"]),
    "Held out": held_out_text,
    "Sessions": lambda version: session_split_text(version["sessions"]),
    "Pins": lambda version: count(version["overrideCount"]),
    "Split changed": lambda version: yes(version["splitChanged"]),
    "Created": lambda version: moment(version["createdAt"]),
    "Warning": lambda version: version["warning"],
}


def version_label(number: int | None) -> str:
    """A version number as references write it.

    :param number: The number, or ``None``.
    :return: ``v2``, or empty.
    """
    return "" if number is None else f"v{number}"


DATASET_USE_COLUMNS: Columns = {
    "What": lambda use: use["what"],
    "Name": lambda use: use.get("name"),
    "Status": lambda use: status(use["phase"]),
    "Version": lambda use: version_label(use["datasetVersion"]),
    "Created": lambda use: moment(use["createdAt"]),
    "ID": lambda use: use["id"],
}
COLUMN_STAT_COLUMNS: Columns = {
    "Column": lambda column: column["name"],
    "Role": lambda column: column["role"],
    "Values": lambda column: count(column["valueCount"]),
    "Empty": lambda column: count(column["nullCount"]),
    "Shortest": lambda column: whole(column["minChars"]),
    "Longest": lambda column: whole(column["maxChars"]),
    "Mean length": lambda column: whole(column["meanChars"]),
    "Most common": lambda column: ", ".join(
        f"{value['value']} ({value['rows']:,})" for value in column["topValues"] or []
    ),
}
TRACE_VERSION_COLUMNS: Columns = {
    "Model version": lambda version: version["modelVersion"],
    "Sessions": lambda version: count(version["sessions"]),
    "Rows": lambda version: count(version["rows"]),
}


def owner(environment: dict) -> str:
    """Who owns an environment, when it isn't the agent it is listed for.

    :param environment: Arena's ``EnvironmentView``.
    :return: ``Arena``, ``shared``, or empty.
    """
    if environment["ownerAgentId"] is None:
        return "Arena"
    return "" if environment["ownerAgentId"] == environment["agentId"] else "shared"


def agents_acting(environment: dict) -> str:
    """Whether several agents act in an environment.

    :param environment: Arena's ``EnvironmentView``.
    :return: ``several``, or empty.
    """
    return "several" if environment["multiAgent"] else ""


def environment_columns(environments: Iterable[dict]) -> Columns:
    """The columns of a list of environments, with which are archived when one is.

    :param environments: Arena's ``EnvironmentView`` rows.
    :return: The columns.
    """
    archived: Columns = (
        {"Archived": lambda environment: yes(bool(environment["archivedAt"]))}
        if any(environment["archivedAt"] for environment in environments)
        else {}
    )
    return {
        "Name": lambda environment: environment["name"],
        "Agents": agents_acting,
        "Owner": owner,
        "Updated": lambda environment: moment(environment["updatedAt"]),
        **archived,
    }


def environment_lines(
    environment: dict, version: str | None, names: dict[str, str]
) -> Lines:
    """What ``arena agent environments show`` shows.

    :param environment: Arena's ``EnvironmentView``.
    :param version: Its current version's name, or ``None`` with no version.
    :param names: Agent names by id.
    :return: The lines.
    """
    return [
        ("Name", environment["name"]),
        ("Description", environment["description"]),
        ("Owner", owner(environment)),
        ("Agents", agents_acting(environment)),
        ("Current version", version),
        ("Shared with", shared_with(environment, names)),
        ("Archived", moment(environment["archivedAt"])),
        ("ID", environment["id"]),
    ]


def failed_check(check: dict | None) -> dict:
    """The first stage of a version's check that failed.

    :param check: The check's results, with its ``checks``, or ``None``.
    :return: Its ``name`` and ``detail``; empty when no stage failed.
    """
    stages = (check or {}).get("checks") or []
    return next((stage for stage in stages if stage["outcome"] == "failed"), {})


def check_failure(check: dict | None) -> str:
    """Where a version's failed check failed, and how.

    :param check: The check's results.
    :return: ``at step: DETAIL``, or empty when no stage says.
    """
    stage = failed_check(check)
    if not stage:
        return ""
    return ": ".join(filter(None, (f"at {stage['name']}", stage.get("detail"))))


def version_note(version: dict, state: str | None, check: dict | None) -> str:
    """Why an environment or file version can't be used, when it can't.

    :param version: Arena's view of the version.
    :param state: Its check's state, or ``None``.
    :param check: Its check's results, or ``None``.
    :return: The reason, or empty.
    """
    if version["archivedAt"]:
        return "archived"
    if state == "failed":
        stage = failed_check(check)
        return f"check failed at {stage['name']}" if stage else "check failed"
    return refusal(version)


def refusal(version: dict) -> str:
    """Why Arena can't check a version, or training refuses it.

    :param version: Arena's view of the version; only some kinds have refusals.
    :return: The reason, or empty.
    """
    return version.get("checkRefusal") or version.get("trainingRefusal") or ""


ENVIRONMENT_VERSION_COLUMNS: Columns = {
    "Version": lambda version: version["versionName"],
    "Source": lambda version: version["sourceKind"],
    "Status": lambda version: status(version["phase"]),
    "Check": lambda version: status(version["checkState"]),
    "Created": lambda version: moment(version["createdAt"]),
    "Note": lambda version: version_note(
        version, version["checkState"], version["sourceCheck"]
    ),
}


def version_origin(version: dict) -> str:
    """Where an environment version comes from: its image, URLs or packages.

    :param version: Arena's ``VersionView``.
    :return: Them, joined by a comma.
    """
    if version["image"]:
        return version["image"]
    if version["url"]:
        urls = version["url"]
        return urls if isinstance(urls, str) else ", ".join(urls)
    packages = version["packages"] or {}
    return ", ".join([*(packages.get("uv") or []), *(packages.get("pip") or [])])


def check_text(version: dict) -> str:
    """An environment version's check: its state, then why it failed or can't run.

    :param version: Arena's ``VersionView``.
    :return: The words.
    """
    state = status(version["checkState"])
    if version["checkState"] == "failed":
        return f"{state} {check_failure(version['sourceCheck'])}".rstrip()
    return ", ".join(filter(None, (state, version["checkRefusal"])))


def environment_version_lines(version: dict) -> Lines:
    """What ``arena agent environments versions show`` shows.

    :param version: Arena's ``VersionView``.
    :return: The lines.
    """
    images = [
        ", ".join(
            filter(
                None,
                (f"{image['compute']}: {status(image['state'])}", image["message"]),
            )
        )
        for image in version["sandboxImages"]
    ]
    return [
        ("Version", version["versionName"]),
        ("Source", version["sourceKind"]),
        ("From", version_origin(version)),
        ("Status", status(version["phase"])),
        ("Check", check_text(version)),
        ("Training", version["trainingRefusal"]),
        ("Entrypoint", version["entrypoint"]),
        ("Turns", version["maxTurns"]),
        *(("Image", image) for image in images),
        ("Created", moment(version["createdAt"])),
        ("Archived", moment(version["archivedAt"])),
        ("ID", version["id"]),
    ]


def file_columns(files: Iterable[dict]) -> Columns:
    """The columns of a list of agent files, with their titles when one has a title.

    :param files: Arena's ``FileView`` rows.
    :return: The columns.
    """
    titles: Columns = (
        {"Title": lambda file: file["title"]}
        if any(file["title"] for file in files)
        else {}
    )
    return {
        "Name": lambda file: file["name"],
        **titles,
        "Current version": lambda file: version_label(
            file["currentVersion"]["version"]
        ),
        "Updated": lambda file: moment(file["updatedAt"]),
    }


def file_note(version: dict) -> str:
    """Why a file version can't be used, when it can't.

    :param version: Arena's ``FileVersionView``, or a rubric's, which adds refusals.
    :return: The reason, or empty.
    """
    check = version["check"] or {}
    return version_note(version, check.get("state"), check.get("details"))


FILE_VERSION_COLUMNS: Columns = {
    "Version": lambda version: version_label(version["version"]),
    "Current": lambda version: yes(version["isCurrent"]),
    "Created": lambda version: moment(version["createdAt"]),
    "By": lambda version: (version["createdBy"] or {}).get("name"),
    "Note": file_note,
}


def file_heading(version: dict) -> str:
    """A file version's reference, and whether it is the current one.

    :param version: Arena's ``FileVersionView``.
    :return: ``NAME:v2 (current)``.
    """
    return version["reference"] + (" (current)" if version["isCurrent"] else "")


JUDGE_COLUMNS: Columns = {
    "Model": lambda judge: judge["model"],
    "$/M in": lambda judge: per_mtok(judge["input_usd_per_mtok"]),
    "$/M out": lambda judge: per_mtok(judge["output_usd_per_mtok"]),
}
