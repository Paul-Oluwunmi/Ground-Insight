from tsfresh.feature_extraction.settings import (
    ComprehensiveFCParameters,
    EfficientFCParameters,
    MinimalFCParameters,
)

comp = ComprehensiveFCParameters()
mini = set(MinimalFCParameters().keys())
eff = set(EfficientFCParameters().keys())

print("COUNT_COMP", len(comp))
print("COUNT_MIN", len(mini))
print("COUNT_EFF", len(eff))
print("---ALL---")
for k in sorted(comp.keys()):
    tags = []
    if k in mini:
        tags.append("minimal")
    if k not in eff:
        tags.append("high_cost")
    print(k + "|" + ";".join(tags))
