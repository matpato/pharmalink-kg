#!/bin/bash
# Tracks if/fi, case/esac, and do/done balance line-by-line through a bash
# script, printing the running depth after each relevant line. Run this
# against your real file and paste the output -- the depth should return to
# exactly 0/0/0 at the end of the file. Wherever it goes negative, or never
# returns to 0, is where the real unclosed block is.
#
# NOTE: comment-stripping only treats '#' as a comment marker when preceded
# by whitespace or start-of-line, so $# and ${#arr[@]} are preserved.

file="$1"
if_depth=0
case_depth=0
do_depth=0

lineno=0
while IFS= read -r line; do
    lineno=$((lineno + 1))
    trimmed=$(echo "$line" | sed -E 's/^[[:space:]]*//; s/(^|[[:space:]])#.*$//')

    for tok in $trimmed; do
        case "$tok" in
            "if") if_depth=$((if_depth + 1)) ;;
            "fi"|"fi;") if_depth=$((if_depth - 1)) ;;
            "case") case_depth=$((case_depth + 1)) ;;
            "esac") case_depth=$((case_depth - 1)) ;;
            "do") do_depth=$((do_depth + 1)) ;;
            "done") do_depth=$((do_depth - 1)) ;;
        esac
    done

    if [ "$if_depth" -lt 0 ] || [ "$case_depth" -lt 0 ] || [ "$do_depth" -lt 0 ]; then
        echo "NEGATIVE BALANCE at line $lineno: if=$if_depth case=$case_depth do=$do_depth"
        echo "  -> $line"
    fi
done < "$file"

echo ""
echo "FINAL BALANCE (should all be 0): if=$if_depth case=$case_depth do=$do_depth"