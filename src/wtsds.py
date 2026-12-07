"""Read WTSDS instances. Job IDs are zero-based array indices."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path


@dataclass(frozen=True)
class WTSDSInstance:
    instance_id: int
    job_count: int
    processing_times: tuple[int, ...]
    weights: tuple[int, ...]
    due_dates: tuple[int, ...]
    setup: tuple[tuple[int, ...], ...]
    initial_setup: tuple[int, ...]
    tau: Decimal
    r: Decimal
    eta: Decimal


def load_instance(path):
    """Load one instance and validate the vectors and required setup pairs."""
    path = Path(path)
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except UnicodeError as error:
        raise ValueError(f"{path}: invalid text encoding: {error}") from error
    lines = iter(
        (number, line.strip())
        for number, line in enumerate(contents.splitlines(), start=1)
        if line.strip()
    )

    def take(field):
        row = next(lines, None)
        if row is None:
            raise ValueError(f"{path}: unexpected end of file while reading {field}")
        return row

    def expect(label):
        number, value = take(label)
        if value != label:
            raise ValueError(f"{path}:{number}: expected {label!r}, found {value!r}")

    def integer(number, value, field):
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: invalid {field}: {value!r}") from error

    def header(field):
        number, line = take(field)
        key, separator, value = line.partition(":")
        if key != field or not separator:
            raise ValueError(f"{path}:{number}: expected {field}:, found {line!r}")
        return integer(number, value, field)

    def vector(label):
        expect(label)
        values = []
        for job in range(job_count):
            field = f"{label} job {job} of {job_count} entries"
            number, line = take(field)
            value = integer(number, line, field)
            if label != "Duedates:" and value < 0:
                raise ValueError(f"{path}:{number}: negative value for {field}: {value}")
            values.append(value)
        return tuple(values)

    instance_id = header("Problem Instance")
    job_count = header("Problem Size")
    if job_count < 1:
        raise ValueError(f"{path}: Problem Size must be positive, found {job_count}")

    expect("Begin Generator Parameters")
    parameters = {}
    while True:
        number, line = take("Generator Parameters")
        if line == "End Generator Parameters":
            break
        key, separator, value = line.partition(":")
        if not separator:
            raise ValueError(f"{path}:{number}: malformed generator parameter: {line!r}")
        if key in ("Tau", "R", "Eta"):
            if key in parameters:
                raise ValueError(f"{path}:{number}: duplicate generator parameter {key}")
            try:
                parameter = Decimal(value.strip())
            except InvalidOperation as error:
                raise ValueError(f"{path}:{number}: invalid {key}: {value!r}") from error
            if not parameter.is_finite():
                raise ValueError(f"{path}:{number}: invalid {key}: {value!r}")
            parameters[key] = parameter
    for key in ("Tau", "R", "Eta"):
        if key not in parameters:
            raise ValueError(f"{path}: missing generator parameter {key}")

    expect("Begin Problem Specification")
    processing_times = vector("Process Times:")
    weights = vector("Weights:")
    due_dates = vector("Duedates:")
    expect("Setup Times:")
    times = {}
    while True:
        number, line = take("Setup Times or End Problem Specification")
        if line == "End Problem Specification":
            break
        columns = line.split()
        if len(columns) != 3:
            raise ValueError(f"{path}:{number}: expected three setup columns: {line!r}")
        previous, job, duration = (integer(number, value, "setup column") for value in columns)
        if not (-1 <= previous < job_count and 0 <= job < job_count):
            raise ValueError(f"{path}:{number}: setup job ID out of range: {line!r}")
        if previous == job or duration < 0:
            raise ValueError(f"{path}:{number}: invalid setup row: {line!r}")
        if (previous, job) in times:
            raise ValueError(f"{path}:{number}: duplicate setup ({previous}, {job})")
        times[previous, job] = duration
    extra = next(lines, None)
    if extra is not None:
        number, line = extra
        raise ValueError(f"{path}:{number}: unexpected content after specification: {line!r}")

    def setup_time(previous, job):
        try:
            return times[previous, job]
        except KeyError as error:
            raise ValueError(f"{path}: missing setup ({previous}, {job})") from error

    jobs = range(job_count)
    return WTSDSInstance(
        instance_id=instance_id,
        job_count=job_count,
        processing_times=processing_times,
        weights=weights,
        due_dates=due_dates,
        setup=tuple(
            tuple(0 if previous == job else setup_time(previous, job) for job in jobs)
            for previous in jobs
        ),
        initial_setup=tuple(setup_time(-1, job) for job in jobs),
        tau=parameters["Tau"],
        r=parameters["R"],
        eta=parameters["Eta"],
    )
