"""The refund trigger for a domestic flight, taken from 14 CFR 260.2 and 260.6.

A flight counts when it was cancelled, when it reached its scheduled airport
180 minutes or more after the scheduled time, or when it was diverted and never
reached its scheduled airport.
"""

DOMESTIC_DELAY_MINUTES = 180
RULE_URL = "https://www.ecfr.gov/current/title-14/chapter-II/subchapter-A/part-260"


def is_trigger(cancelled, arrival_delay, diverted=False, reached_destination=True):
    """True when passengers who turn down the alternative are owed their fare.

    `arrival_delay` is in minutes against the original schedule. For a diverted
    flight that did reach its destination, pass the delay on reaching it.
    A flown flight with no arrival delay on record raises, because guessing
    either way would hide a gap in the data.
    """
    if cancelled:
        return True
    if diverted and not reached_destination:
        return True
    if arrival_delay is None:
        raise ValueError("a flight that was not cancelled needs an arrival delay")
    return arrival_delay >= DOMESTIC_DELAY_MINUTES
