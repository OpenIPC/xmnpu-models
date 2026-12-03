# sanitize.py <a.xmm> <b.xmm> <out.xmm>
#
# XMTVMC writes host memory into the tensor table at the end of an .xmm: whole
# 8-byte host pointers, and 4-byte struct padding left uninitialised beside a
# 32-bit field, which holds the stale upper half of one. Neither means
# anything on the camera, but both follow the build host's memory layout, so
# they make every build different.
#
# <a> and <b> are the same model built twice: <a> without address-space
# randomisation, <b> (compile.sh) with it. Every 4-byte word that differs
# between them is host memory, and is zeroed -- that word only: the 32-bit
# value beside a word of padding is real, the same in both, and stays.
#
# Except a word that holds the upper half of a host address. Under
# randomisation that half takes only a few values, so on some builds <b>
# agrees with <a> on it and it does not differ at all; zeroing it only when it
# happens to differ would make the output depend on <b>'s luck, which is how
# the v4 release kept three that a rebuild of its commit zeroed. Without
# randomisation it is fixed on any x86-64 host -- 0x7fff for the stack and
# mmap, 0x5555 for the PIE heap -- so such a word keeps <a>'s value whether or
# not it differs (whatever <b> holds there), and the output is the same every
# time. A word that is equal in the two builds is never changed.
#
# A pointer need not sit on a 4-byte boundary (pointer_at() below): where a
# run of differences is the middle of one, its low five bytes are zeroed and
# the rest of it kept, so a field packed against it stays as it is.
#
# Refuses, rather than zeroing anything else, when the builds differ in a way
# host memory cannot explain: different sizes, a run of differing bytes longer
# than a pointer, or more than MAX_WORDS words.
import struct
import sys

MAX_WORDS = 512

a = bytearray(open(sys.argv[1], "rb").read())
b = open(sys.argv[2], "rb").read()
if len(a) != len(b):
    sys.exit(f"sanitize: builds differ in size ({len(a)} and {len(b)})")

diff = [i for i in range(len(a)) if a[i] != b[i]]
if not diff:
    sys.exit("sanitize: the two builds are identical; the second was not randomised")
run_lo = run_hi = diff[0]
for i in diff[1:] + [None]:
    if i is not None and i == run_hi + 1:
        run_hi = i
        continue
    if run_hi - run_lo >= 8:
        sys.exit(f"sanitize: {run_hi - run_lo + 1} differing bytes at {run_lo:#x}, "
                 "longer than a pointer")
    if i is not None:
        run_lo = run_hi = i

UPPER_A = (0x7FFF, 0x5555)          # the halves without randomisation
UPPER_BYTE = (0x7F, 0x55, 0x56)     # a user address's top byte, unrandomised


def word(buf, w):
    return struct.unpack_from("<I", buf, w)[0]


def pointer_at(lo, hi):
    """The start of the host pointer a run of differing bytes [lo, hi] is
    the randomised middle of, or None. XMTVMC packs some of its structs, so
    a pointer need not be aligned: the plate STN has one at an odd offset
    with a real field right after it, which an aligned word would take with
    it. A pointer is 8 bytes whose top two are zero and whose sixth is a
    user address's top byte in the unrandomised build, and randomisation
    moves its second to fourth bytes."""
    found = None
    for st in range(max(0, hi - 5), lo + 1):
        if st + 8 > len(a) or not (st <= lo and hi <= st + 5):
            continue
        if not any(st + k in range(lo, hi + 1) for k in (1, 2, 3)):
            continue
        if a[st + 5] in UPPER_BYTE and a[st + 6] == a[st + 7] == 0 and b[st + 6] == b[st + 7] == 0:
            if found is not None:
                return None
            found = st
    return found


runs, lo = [], diff[0]
for i, j in zip(diff, diff[1:] + [None]):
    if j != i + 1:
        runs.append((lo, i))
        lo = j
pointers, rest = set(), []
for lo, hi in runs:
    st = pointer_at(lo, hi)
    if st is None:
        rest.extend(range(lo, hi + 1))
    else:
        pointers.add(st)

differing = sorted({i - i % 4 for i in rest})
kept = [w for w in differing if word(a, w) in UPPER_A]
zeroed = [w for w in differing if w not in set(kept)]
if len(zeroed) + len(pointers) > MAX_WORDS:
    sys.exit(f"sanitize: {len(zeroed)} words and {len(pointers)} pointers to zero, "
             "more than host memory explains")
for st in pointers:
    a[st:st + 5] = bytes(5)  # the top three keep their unrandomised value
for w in zeroed:
    a[w:w + 4] = bytes(4)
open(sys.argv[3], "wb").write(a)
print(f"sanitize: zeroed {len(pointers)} host pointers and {len(zeroed)} differing words; "
      f"kept {len(kept)} address upper halves at their unrandomised value")
