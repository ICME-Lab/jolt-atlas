"""Install the constant-suffix evaluation in a private copy of the FFN author."""
from pathlib import Path

def change(name,edits):
    p=Path(name)
    text=p.read_text()
    for src,dst in edits:
        if isinstance(src,tuple):
            left,right=src
            src=text[text.index(left):text.index(right,text.index(left))]
        assert text.count(src)==1,src
        text=text.replace(src,dst)
    p.write_text(text)
change("project.rs",[
    ("w.parts[l].words.as_slice()","&w.parts[l].words[..retained(c)]"),
    ("; c.n()];","; retained(c)];")])
change("paired.inc",[
    ("let mut levels = Vec::new();","let mut levels = Vec::new(); let mut pads=Vec::new();"),
    ("if v.len() != n","if v.len() > n"),
    ("let mut layer = (0..n)","let first = (0..v.len())"),
    ("i * 2 & (n - 1)","2*(i%(v.len()/2))"),
    ("i >> (bits - 1)","i/(v.len()/2)"),
    (("while layer.len() > 2","roots = [layer"),"""
        let layer=lift_layers(first,n,z.map(|c|Frac(E::zero(),c*c)),Frac::merge,&mut levels,&mut pads);
        """),
    ("levels,\n        vec![r]","levels,pads,\n        vec![r]"),
    ("bottom,\n        x,","bottom,vec![(1,[Frac(E::zero(),pole);2])],\n        x,")])
change("fraction.inc",[
    ("levels,\n        vec![],","levels,vec![],\n        vec![],"),
    ("mut levels: Vec<Vec<Frac>>,","mut levels: Vec<Vec<Frac>>,mut pads:Vec<Padding<Frac>>,"),
    ("let mut v = levels.pop().unwrap_or_default();",
     "let mut v = levels.pop().unwrap_or_default();let pad=pads.pop().unwrap_or((1,[Frac(E::zero(),E::zero());2]));"),
    ("tree_message(\n                    &v,","suffix_msg(\n                    &v,"),
    ("prior,\n                    |a, b| project","prior,pad,\n                    |a, b| project"),
    ("fold_tree(&mut v, |l, r| l.line(r, a));","fold_tree(&mut v, |l, r| l.line(r, a));restore_tiles(&mut v,1<<(x.len()-round),pad);")])
change("ranges.inc",[
    ("let mut levels = Vec::new();","let mut levels = Vec::new(); let mut pads=Vec::new();"),
    ("if words.len() != n","if words.len() > n"),
    ("let mut v = (0..n * 2)","let first = (0..words.len() * 2)"),
    ("i & (n - 1)","i%words.len()"),
    ("z[i / n]","z[i / words.len()]"),
    (("while v.len() > 2","roots.copy_from_slice"),"""
        let v=lift_layers(first,2*n,z.map(|c|c*c),|a,b|a*b,&mut levels,&mut pads);
        """),
    ("let mut y = Vec::with_capacity","let pad=if depth==bits{(1,[pole;2])}else{pads.pop().unwrap_or((2,z))};let mut y = Vec::with_capacity"),
    ("tree_message(","suffix_msg("),("prior,\n                    |a, b|","prior,pad,\n                    |a, b|"),
    ("fold_tree(&mut v, |a, b| a + t * (b - a));","fold_tree(&mut v, |a, b| a + t * (b - a));restore_tiles(&mut v,1<<(x.len()-k),pad);")])
change("main.rs",[('include!("data.rs");','include!("data.rs");\ninclude!("suffix.rs");')])
