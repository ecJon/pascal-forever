#!/usr/bin/env python3
"""The sm_75 -> sm_61 machine: the stock Machine with the sm_57 (sm_61) descriptions in the
target seat and the rules of rules-sm61.tsv (map_sm61.py's mechanical correspondence).

Everything of the stock Machine works here unchanged: the decoder, the rule construction
(remap.Rule maps the fields by what they hold, not by position), and the rule application.
The distances stay the stock ones (distances-sm61 is not measured yet) and are not read by
the rule analysis.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md as M
import machine as MC
import remap
from latency import operation_sets


class Machine61(MC.Machine):
    def __init__(self, distances=None):
        super().__init__(distances)
        self.md70 = M.load(57, maxwell=True)
        self.d70 = M.Decoder(self.md70)
        self.sets70 = operation_sets(57)
        # Which uniform-register classes have an ordinary counterpart on Pascal.
        self.rules = {}
        for name, (good, bad) in remap.candidates(self.md75, self.d75, self.md70, self.d70).items():
            if good:
                self.rules[name] = good
        self.rule_of = {}
        path = os.path.join(HERE, 'rules-sm61.tsv')
        for line in open(path):
            if not line.startswith('#'):
                a, b, n = line.rstrip('\n').split('\t')
                self.rule_of[a] = b
        self._cache = {75: {}, 70: {}}
        self._rules = {}
        self._uses = {}

    def rule(self, a, b, drop=(), relax=False):
        """The rule from sm_75 class `a` to sm_61 class `b` (names), or None when their fields do
        not correspond. `drop`: fields of `a` left to the caller. `relax`: the target operand
        types the Maxwell descriptions leave undeclared stand in by kind and width."""
        key = (a, b, drop, relax)
        if key not in self._rules:
            r = remap.Rule(self.md75, self.d75, self.md75.by_name[a], self.md70, self.d70, self.md70.by_name[b], drop, relax) if b in self.md70.by_name else None
            self._rules[key] = r if r is not None and r.ok else None
        return self._rules[key]
