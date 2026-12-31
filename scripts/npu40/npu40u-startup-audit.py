#!/usr/bin/env python3
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
"""Compare the start-up, the rules and the credits of generated USB NPU stick programs with published ones."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess


FEED, WEIGHT, POST, VEC, SFU, ACT, SYS, AUX, LOAD_SYNC, STORE_SYNC, STORE = range(11)
BRANCHES = (0x68, 0x6A, 0x6B)
MAC = {9: FEED, 5: WEIGHT, 3: POST}


# FIRST rules of generated programs that the published files leave open. Each names the unit, what
# it signals and what it waits for. None of those files has a max pool, or a unary operation that
# loads from DDR and stores right back.
OPEN = {
    (0, 0, 1 << AUX | 1 << STORE, 0xC000 | 1 << ACT | 1 << AUX): "max pool",
    (0, 0, 1 << SFU | 1 << ACT, 0xC000 | 1 << ACT | 1 << STORE): "load of a unary block",
}


class Refused(ValueError):
    pass


def bits(*units):
    return sum(1 << unit for unit in units)


def units(mask):
    return (unit for unit in range(11) if mask & (1 << unit))


def artifact(n40c, path, target):
    ledger = json.loads(subprocess.run(
        [n40c, "inspect", path, "--census"], check=True, capture_output=True, timeout=90,
    ).stdout)
    header = ledger["header"]
    if header["target_arch"] != target or header["format_version"] not in (7, 8):
        raise Refused(f"{path.name}: wrong target or container format")
    bundles = ledger["bundles"]
    images = []
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mem:
        for bundle in bundles:
            for blob in bundle["blobs"] + bundle["inb"]:
                if blob["kind"] not in (0xFF14, 0xFF40):
                    continue
                if target == 3 and not any(loc["mode_mask"] == 0x20 for loc in blob["locs"]):
                    continue
                raw = mem[blob["offset"]:blob["offset"] + blob["bytes"]]
                if hashlib.sha256(raw).hexdigest() != blob["sha256"]:
                    raise Refused(f"{path.name}: program digest differs")
                images.append((blob["kind"], list(struct.iter_unpack("<II", raw))))
                if target == 3 and {kind for kind, _ in images} == {0xFF14, 0xFF40}:
                    return images
    return images


def op(word):
    return word[1] >> 24


def fields(word):
    lo, hi = word
    return hi >> 20 & 15, hi & 0xFFFFF, lo >> 16, lo & 0xFFFF


def first_rules(words):
    """Fields of every FIRST rule of a program.

    A register-sourced rule (opcode 0) counts with each value its two registers may hold. Two
    operations of the public files (0x30 and 0x32) set a register to one of two 16-bit constants,
    and which two values go together isn't known. So each rule comes with True if its values are
    certain, and False if it is one of several pairs. A rule whose registers aren't set in the same
    straight stretch of code is left out.
    """
    entries = {word[0] // 8 for word in words if op(word) in BRANCHES}
    values = {0: {0}, 1: {1}}
    for pc, word in enumerate(words):
        lo, hi = word
        opcode, dst, second = hi >> 24, hi & 63, hi >> 6 & 63
        if pc in entries:
            values = {0: {0}, 1: {1}}
        if opcode == 4:
            yield fields(word), True
        elif opcode == 0 and hi | lo:
            both = hi << 32 | lo
            signals, waits = values.get(both >> 18 & 63, ()), values.get(both & 63, ())
            for signal in signals:
                for wait in waits:
                    rule = hi >> 20 & 15, hi & 0xFFFF0, signal, wait
                    yield rule, len(signals) * len(waits) == 1
        elif opcode == 0x20:
            values[dst] = {lo}
        elif opcode == 0x24:
            values[second], values[dst] = {lo >> 16}, {lo & 0xFFFF}
        elif opcode in (0x30, 0x32):
            values[dst] = {lo >> 16, lo & 0xFFFF}
        elif 0x20 <= opcode < 0x68 or opcode == 0x77:
            values.pop(dst, None)
            if opcode == 0x2C:
                values.pop(second, None)


def is_bell(word):
    lo, hi = word
    return (op(word) == 12 and (hi >> 21) & 7 == 1 and hi & 0x1FFFFF == 0
            and lo & 0x10FFF == 0x10800)


def completion(words):
    bells = [i for i, word in enumerate(words) if is_bell(word)]
    if len(bells) != 1:
        raise Refused("expected one completion bell")
    bell, = bells
    if [op(w) for w in words[bell+1:bell+10]] != [0x6C, 0x6C] + [0x7C] * 7:
        raise Refused("completion lacks its fences or halt")
    return tuple((op(w), fields(w) if op(w) == 4 else None)
                 for w in words[bell-5:bell+10])


def loader_seed(boot):
    # Follow it to its copy in word 6. The body replaces the rest.
    effects, visited, pc = [], set(), 0
    registers = [None] * 64
    registers[:2] = 0, 1
    while len(boot) == 16 and pc < 16 and pc not in visited:
        visited.add(pc)
        lo, hi = word = boot[pc]
        if op(word) not in (4, 12, 0x20, 0x24, 0x68):
            raise Refused(f"loader word {pc}: uncounted operation {op(word):#x}")
        if op(word) == 0x68 and word != (0, 0x68000040) and (hi != 0x68000000 or lo % 8):
            raise Refused(f"loader word {pc}: unknown control operation")
        if op(word) == 0x20:
            registers[hi & 63] = lo
        elif op(word) == 0x24:
            registers[hi >> 6 & 63], registers[hi & 63] = lo >> 16, lo & 65535
        registers[:2] = 0, 1
        if op(word) in (4, 12):
            effects.append(word)
        if op(word) == 12:
            break
        pc = lo // 8 if hi == 0x68000000 else pc + 1
    if (pc != 6 or op(boot[7]) != 0x6C or len(effects) != 2 or op(effects[0]) != 4
        or fields(effects[0]) != (0, 0, bits(SYS), 0)
        or op(effects[1]) != 12 or effects[1][1] >> 21 & 7 != 1
        or effects[1][0] & (1 << 16)):
        raise Refused("unaccounted loader credit")
    lo, hi = effects[1]
    length, lines, source_step, step, target = (registers[r & 63] for r in (
        hi >> 3, (hi & 7) << 3 | lo >> 29, hi >> 9, lo >> 17, lo >> 23))
    if (lo & 0xF0F != 0x800 or target != 0x800000 or None in (length, lines)
        or length * lines < 128 or lines > 1 and not length == source_step == step):
        raise Refused("the loader does not copy a program over itself")
    return Counter({(SYS, SYS): 1})


class Ledger:
    def __init__(self, credits):
        self.credits = credits.copy()
        self.pending = defaultdict(deque)

    def issue(self, source, rule):
        self.pending[source].append(rule)
        self.settle()

    def settle(self):
        changed = True
        while changed:
            changed = False
            for source, queue in self.pending.items():
                if not queue:
                    continue
                signal, wait = queue[0]
                if any(not self.credits[source, producer] for producer in units(wait)):
                    continue
                if wait & 0xC000:
                    # The wait for a declared memory region that names this unit as its user.
                    if not self.credits["region", 1 << source]:
                        continue
                    self.credits["region", 1 << source] -= 1
                queue.popleft()
                for producer in units(wait):
                    self.credits[source, producer] -= 1
                for consumer in units(signal):
                    self.credits[consumer, source] += 1
                changed = True


def expected_at_gate(usb):
    credits = Counter({(unit, unit): 1 for unit in MAC.values()})
    credits.update({(SYS, unit): 2 for unit in MAC.values()})
    credits.update({(unit, unit): 1 for unit in (VEC, SFU, ACT, SYS, LOAD_SYNC, STORE_SYNC, STORE)})
    if usb:
        credits[AUX, AUX] = 1
    else:
        credits[WEIGHT, FEED] = 2
    return credits


def count(body, entry, seed, usb, defer_aux=False, zero_row_steps=1):
    ledger = Ledger(seed)
    registers = [0, 1] + [None] * 62
    rules = {}
    sites = {}
    pending = None
    aux_rule = None
    aux_after_first = None
    primers = []
    mac_count = 0
    visited = set()
    pc = entry
    gate_wait = bits(VEC, SFU, ACT, SYS, STORE_SYNC) | (bits(AUX) if usb else 0)
    while 0 <= pc < len(body) and pc not in visited:
        visited.add(pc)
        lo, hi = word = body[pc]
        opcode = op(word)
        dst = hi & 63
        if opcode == 0x20:
            registers[dst] = lo
        elif opcode == 0x24:
            registers[hi >> 6 & 63], registers[dst] = lo >> 16, lo & 65535
        elif opcode == 0x2C:
            registers[dst], registers[hi >> 6 & 63] = registers[lo >> 26], registers[lo >> 20 & 63]
        elif opcode == 0x2E:
            registers[dst] = registers[lo >> 26]
        elif opcode in (4, 5, 6):
            channel, flags, signal, wait = fields(word)
            if flags or (signal | wait) & ~bits(*range(11)):
                raise Refused(f"word {pc}: unknown dependency flags or engine")
            sites[pc] = (opcode, channel, signal, wait)
            rule = (signal, wait)
            if channel == 0:
                if opcode != 4 or pending is not None:
                    raise Refused(f"word {pc}: overwritten or multi-step single-use dependency")
                pending = rule
            elif channel in MAC:
                rules[channel, opcode] = rule
            else:
                raise Refused(f"word {pc}: unmodeled MAC channel {channel}")
        elif opcode == 12 or 0x14 <= opcode <= 0x1B:
            if pending is None:
                raise Refused(f"word {pc}: operation without its dependency")
            rule, pending = pending, None
            if opcode == 12:
                source = ACT + (hi >> 21 & 7)
                if source > STORE or source == AUX:
                    raise Refused(f"word {pc}: unknown DMA unit")
                ledger.issue(source, rule)
                if source == ACT and lo == 1 << 16 and rule[1] & bits(VEC, SFU):
                    if rule != (bits(ACT), gate_wait):
                        raise Refused(f"word {pc}: activation gate prerequisites differ")
                    if any(ledger.pending.values()):
                        raise Refused(f"word {pc}: activation gate has unpaid waits")
                    if ledger.credits != expected_at_gate(usb):
                        raise Refused(f"word {pc}: startup leaves missing or surplus credits")
                    if mac_count != 2 or aux_rule is not None:
                        raise Refused(f"word {pc}: incomplete MAC or auxiliary sequence")
                    return sites, primers, aux_after_first, pc
            else:
                indices = [((hi << 32) | lo) >> (53 - i*5) & 31 for i in range(10)]
                operands = [registers[i] for i in indices]
                flag = lo & 255
                if usb and (any(value != 0 for value in operands)
                            or (opcode < 0x18 and flag not in (0x10, 0x20))
                            or (opcode >= 0x18 and flag != 0)):
                    raise Refused(f"word {pc}: undocumented startup compute operands")
                if usb and opcode < 0x18 and flag == 0x10:
                    primer = "auxiliary vector"
                    if aux_rule is not None:
                        raise Refused(f"word {pc}: second auxiliary vector before the first one's credits")
                    if defer_aux:
                        aux_rule = rule
                    else:
                        ledger.issue(AUX, rule)
                    aux_after_first = ledger.credits[ACT, AUX]
                else:
                    source = VEC if opcode < 0x18 else SFU
                    primer = "vector" if source == VEC else "SFU"
                    if source == VEC and aux_rule is not None:
                        ledger.issue(AUX, aux_rule)
                        aux_rule = None
                    ledger.issue(source, rule)
                primers.append((pc, primer))
        elif 0x10 <= opcode <= 0x13:
            rows = registers[hi >> 16 & 31]
            passes = registers[hi >> 11 & 31]
            if lo & 0xFF != 0x20 or (rows, passes) != ((0, 0) if usb else (2, 1)):
                raise Refused(f"word {pc}: unexpected MAC priming form")
            for channel, source in MAC.items():
                phases = (4,) * zero_row_steps if usb else (4, 6)
                if (channel, 4) not in rules or any((channel, phase) not in rules for phase in phases):
                    raise Refused(f"word {pc}: missing MAC dependency")
                if usb and any((channel, phase) in rules for phase in (5, 6)):
                    raise Refused(f"word {pc}: zero-row MAC has a MID/LAST rule")
                for phase in phases:
                    ledger.issue(source, rules[channel, phase])
            if usb:
                rules.clear()
            mac_count += 1
        elif opcode == 0x68 and hi & 0xFFFFFF == 1 << 6 and lo == 0:
            pass  # Stall / fall through at the resident entry.
        elif opcode == 0x68 and hi & 0xFFFFFF == 0 and lo % 8 == 0:
            pc = lo // 8
            continue
        elif opcode == 0x6C:
            pass
        else:
            raise Refused(f"word {pc}: uncounted startup operation {opcode:#x}")
        registers[:2] = 0, 1
        pc += 1
    raise Refused("startup exited or looped before the activation gate")


def count_to_halt(body, entry, seed):
    """Run the scalar part of a generated program to its halt and count the credits of every
    operation. Each one has to get what it waits for. Returns the number of operations."""
    ledger = Ledger(seed)
    registers = [0] * 64
    rules, single, operations = {}, None, 0
    pc = entry
    for _ in range(20_000_000):
        registers[:2] = 0, 1
        lo, hi = word = body[pc]
        opcode, dst, second = hi >> 24, hi & 63, hi >> 6 & 63
        pc += 1
        if opcode == 0x20:
            registers[dst] = lo
        elif opcode == 0x24:
            registers[second], registers[dst] = lo >> 16, lo & 0xFFFF
        elif opcode == 0x2C:
            registers[dst], registers[second] = registers[lo >> 26], registers[lo >> 20 & 63]
        elif opcode == 0x2E:
            registers[dst] = registers[lo >> 26]
        elif opcode in (0x48, 0x4C) and hi >> (20 if opcode == 0x48 else 18) & 15 == 0:
            other = lo if opcode == 0x48 else registers[hi >> 12 & 63]
            registers[dst] = registers[second] + other & 0xFFFFFFFF
        elif opcode in BRANCHES:
            a, b = registers[second], registers[dst]
            if hi != 0x68000040 and {0x68: True, 0x6A: a == b, 0x6B: a < b}[opcode]:
                pc = lo // 8
        elif opcode == 8:
            for user in units(registers[hi >> 8 & 63]):
                ledger.credits["region", 1 << user] += 1
            ledger.settle()
        elif opcode in (4, 6):
            channel, _, signal, wait = fields(word)
            if (signal | wait) & 0x3800 or signal & 0xC000 or (opcode == 6 and not channel):
                raise Refused(f"word {pc - 1}: a rule no Single program uses")
            if channel:
                rules[channel, opcode] = signal, wait
            else:
                single = signal, wait
        elif opcode == 12 or 0x10 <= opcode <= 0x1B:
            operations += 1
            if opcode == 12:
                if hi >> 21 & 7 not in (0, 1, 3, 4, 5):
                    raise Refused(f"word {pc - 1}: unknown DMA unit")
            if not 0x10 <= opcode <= 0x13 and single is None:
                raise Refused(f"word {pc - 1}: an operation without a rule of its own")
            if opcode == 12:
                ledger.issue(ACT + (hi >> 21 & 7), single)
                single = None
            elif opcode <= 0x13:
                for channel, unit in MAC.items():
                    # The feed's LAST rule at the end of the start-up belongs to no operation.
                    if (channel, 4) not in rules:
                        raise Refused(f"word {pc - 1}: a MAC without a rule of its own")
                    ledger.issue(unit, rules.pop((channel, 4)))
            else:
                vector = AUX if lo & 0xFF < 0x20 else VEC
                ledger.issue(vector if opcode < 0x18 else SFU, single)
                single = None
        elif opcode in (0x6C, 0x7C):
            # Nothing after a fence can help an operation before it.
            stuck = {unit: len(queue) for unit, queue in ledger.pending.items() if queue}
            if stuck:
                raise Refused(f"word {pc - 1}: operations left waiting, by unit: {stuck}")
            if opcode == 0x7C:
                return operations
        elif opcode != 0x77:
            raise Refused(f"word {pc - 1}: uncounted operation {opcode:#x}")
    raise Refused("no halt")


def rearranged(body, order):
    """The words of `body` in a new order, with branches that still lead to the same words."""
    # A branch to a deleted word leads to the next one that is left.
    place = {}
    for at, old in enumerate(order):
        place.setdefault(old, at)
    after = len(order)
    for old in reversed(range(len(body))):
        after = place.setdefault(old, after)
    result = []
    for old in order:
        lo, hi = body[old]
        if hi >> 24 in BRANCHES and hi != 0x68000040:
            if lo % 8 or lo // 8 >= len(body):
                raise Refused(f"word {old}: branch out of the program")
            lo = place[lo // 8] * 8
        result.append((lo, hi))
    return result


def mutations(body, offset, gate):
    # Mutate the priming issue and its own one-use dependency together.
    start = offset - 1
    if op(body[start]) != 4:
        raise Refused(f"word {offset}: primer without its dependency next to it")
    pair = [start, offset]
    before, after = list(range(start)), list(range(offset + 1, len(body)))
    until_gate = list(range(offset + 1, gate + 1))
    return (
        ("delete", rearranged(body, before + after)),
        ("double", rearranged(body, before + pair + pair + after)),
        ("move after gate", rearranged(
            body, before + until_gate + pair + list(range(gate + 1, len(body))))),
    )


def usb_parts(n40c, path):
    images = artifact(n40c, path, 7)
    [body] = [words for kind, words in images if kind == 0xFF40]
    [boot] = [words for kind, words in images if kind == 0xFF14]
    if op(body[7]) != 0x6C:
        raise Refused(f"{path.name}: cold entry missing fence")
    return body, boot


def entry_counts(body, boot):
    cold_seed = loader_seed(boot)
    warm = count(body, 0, Counter(), True)
    cold = count(body, 7, cold_seed, True)
    if warm[1] != cold[1]:
        raise Refused("entry paths use different primers")
    same_end = count(body, 7, cold_seed, True, defer_aux=True)
    if same_end[:2] != cold[:2] or (cold[2], same_end[2]) != (1, 0):
        raise Refused("intermediate-credit witness did not distinguish the two models")
    if warm[3] != cold[3]:
        raise Refused("entry paths reach different gates")
    return warm[0] | cold[0], cold[1], cold[3]


def require_refusal(altered, entry, seed, **kwargs):
    try:
        count(altered, entry, seed, True, **kwargs)
    except Refused as error:
        return str(error)
    raise Refused("the counter accepted a deliberately invalid credit sequence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n40c", type=Path)
    parser.add_argument("--derive", type=Path, nargs=2, required=True)
    parser.add_argument("--holdout", type=Path, nargs=2, required=True)
    parser.add_argument("--npu40", type=Path, nargs="+", required=True)
    parser.add_argument("--generated", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if len({path.resolve() for path in args.derive + args.holdout}) != 4:
        raise Refused("derivation and holdout files must be distinct")
    print("Go: each generated program runs to its halt on both entries with every wait paid, the public "
          "programs have all of its FIRST rules except those listed as open choices, and validation "
          "has no warnings.")
    print("Stop: any accepted mutation or residual/missing credit.")
    observed = set()
    first_sites = set()
    checked = []
    for path in args.derive:
        body, boot = usb_parts(args.n40c, path)
        sites, _, _ = entry_counts(body, boot)
        observed.update(sites.values())
        first_sites.update(fields(word) for word in body if op(word) == 4)
        print(f"derive {path.name}: {len(sites)} startup dependency sites")
        checked.append((path, body, boot))
    for path in args.holdout:
        body, boot = usb_parts(args.n40c, path)
        sites, primers, gate = entry_counts(body, boot)
        unseen = sum(value not in observed for value in sites.values())
        unseen_body = sum(fields(word) not in first_sites for word in body if op(word) == 4)
        print(f"holdout {path.name}: {len(sites)} startup dependency sites, {unseen} unseen")
        print(f"  whole body FIRST sites outside derivation fields: {unseen_body}")
        if unseen:
            raise Refused("unseen startup dependency fields in holdout")
        for offset, primer in primers:
            if primer == "SFU":
                continue
            for name, altered in mutations(body, offset, gate):
                warm = require_refusal(altered, 0, Counter())
                cold = require_refusal(altered, 7, loader_seed(boot))
                print(f"  {name} {primer}: refused at warm and cold entry ({warm}; {cold})")
        checked.append((path, body, boot))
    for n in (0, 2):
        _, body, boot = checked[0]
        why = require_refusal(body, 7, loader_seed(boot), zero_row_steps=n)
        print(f"MAC model with {n} FIRST steps per channel: refused ({why})")
    print("Both vector hypotheses leave the same final credits. Immediately after the auxiliary "
          "operation, they predict one versus zero auxiliary-source credits held by activation DMA.")
    for path in args.npu40:
        images = artifact(args.n40c, path, 3)
        [body] = [words for kind, words in images if kind == 0xFF40]
        [boot] = [words for kind, words in images if kind == 0xFF14]
        npu40_cold, *_ = count(body, 7, loader_seed(boot), False)
        npu40_warm, *_ = count(body, 0, Counter(), False)
        print(f"PCIe NPU card control {path.name}: counted {len(npu40_cold | npu40_warm)} "
              "startup dependency sites on cold/warm entry using FIRST and LAST per MAC channel.")
    tails = [completion(body) for _, body, _ in checked]
    if any(tail != tails[0] for tail in tails):
        raise Refused("public completion sequences differ")
    # The start of all four is the same, except for the addresses of the parameters and the tables.
    openings = {tuple(word for pc, word in enumerate(body[:74]) if pc not in (11, 15))
                for _, body, _ in checked}
    if len(openings) != 1:
        raise Refused("the public programs start differently")
    print("The first 74 words of the public programs are the same, except words 11 and 15.")
    for path, _, _ in checked:
        report = subprocess.run([args.n40c, "validate", path], check=True,
                                capture_output=True, text=True, timeout=90).stdout
        print(f"{path.name}: {report.splitlines()[0].split()[0]} in n40c validate")
    masks = {}
    for _, body, _ in checked:
        for rule, certain in first_rules(body):
            masks[rule] = masks.get(rule, False) or certain
    unsure = set()
    failed = False
    for path in args.generated:
        body, boot = usb_parts(args.n40c, path)
        try:
            entry_counts(body, boot)
            total = {count_to_halt(body, 0, Counter()), count_to_halt(body, 7, loader_seed(boot))}
            credits = f"accepted, all of {max(total)} operations run"
        except Refused as error:
            credits = f"refused ({error})"
        if completion(body) != tails[0]:
            raise Refused(f"{path.name}: completion differs")
        counted = [rule for rule, _ in first_rules(body)]
        unsure.update(rule for rule in counted if masks.get(rule) is False)
        absent = Counter(site[0] for site in counted if site not in masks and site not in OPEN)
        chosen = Counter(OPEN[site] for site in counted if site in OPEN and site not in masks)
        validated = subprocess.run([args.n40c, "validate", path], check=True,
                                   capture_output=True, text=True, timeout=90).stdout
        warnings = int(re.search(r"warnings=(\d+)", validated).group(1))
        print(f"{path.name}: completion matches, startup credits {credits}, "
              f"{absent.total()}/{len(counted)} FIRST rules of the whole program unseen "
              f"by channel {dict(sorted(absent.items()))}, {warnings} validation warnings."
              + (f" Open choices: {dict(chosen)}." if chosen else ""))
        failed |= bool(absent) or warnings != 0 or credits.startswith("refused")
    print(f"{len(unsure)} different rules of the generated programs occur in the public ones only as "
          "one of several possible pairs of values:")
    for channel, flags, signal, wait in sorted(unsure):
        print(f"  channel {channel}, flags {flags:#x}, signals {signal:#06x}, waits for {wait:#06x}")
    if failed:
        raise SystemExit("Generated startup qualification missed. Keep the files simulator only.")


if __name__ == "__main__":
    main()
