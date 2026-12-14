# Only in the temporary offline planner. Preserve the first two
# subring dimensions for the 24-variable weight and digit groups.
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/schedule_params/suffix_dp/precommit_openings.rs"
s=p.read_text()
start="    let class_domains = classes"
point="    if class_domains.iter().any(Vec::is_empty) {"
assert s.count(start)==s.count(point)==1
s=s.replace(start,start.replace("let ","let mut ")).replace(point,"""    for (indices, domain) in classes.iter().zip(class_domains.iter_mut()) {
        let i = indices[0];
        if i < 2 && key.precommitteds[i].group.num_vars() == 24 {
            let target = [128,64][i];
            domain.retain(|x| x.challenge_dimension(0) == target);
        }
    }
"""+point)
p.write_text(s)
