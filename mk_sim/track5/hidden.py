"""Scoring-only categorical shared biases. No native silicon or EP8 claims."""
from .risk import generate_scenarios


def scenarios(name):
    levels = {"B5":(3.8,4.2,4.5),"B10":(2.5,3.,4.),"B11":(9.,10.,11.),"B12":(15.,16.,17.)}
    return generate_scenarios(88771,levels[name],256)
