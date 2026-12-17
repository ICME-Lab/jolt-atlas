"""Use the pinned application with counters, and a separate greedy I0573 arm."""
from pathlib import Path
import sys
b=Path(sys.argv[1])
source=(Path(__file__).resolve().parents[1]/'opening-transcript/install.py').read_text()
exec(source[source.index('def edit'):source.index('with (b/')]+source[source.index("path=b/'build/src/main.rs'"):])
src=b/'tied/src'
# Keep exactly the previous zeros. F2990 applies to this count, including the tail.
p=src/'sum.rs'
s=p.read_text()
p.write_text(s[:s.index('    let mut t = n;',s.index('fn layout('))]+'''    let tail=n%(1<<21);
    let mut rem=n-tail+if tail==0 {0} else {tail.next_power_of_two().max(1<<14)};
    let mut spans=vec![];
    while rem>0 {
        let bits=(*CAP.get().unwrap()).min(rem.ilog2() as usize);
        assert!(bits>=14);
        spans.push(1<<bits);
        rem-=1<<bits;
    }
    spans
}
'''+s[s.index('fn padded('):])
p=src/'gpu.rs'
edit(p,'(14..=21)','(14..=26)')
edit(p,'const CUT: usize','''static READS: std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);
const CUT: usize''')
edit(p,'let [end, c] = acc.finish::<2>(blocks);','''let [end, c] = acc.finish::<2>(blocks);
        READS.fetch_add(1,std::sync::atomic::Ordering::Relaxed);''')
edit(p,'fn report() {','''fn report() {
    eprintln!("readbacks,{}", READS.load(std::sync::atomic::Ordering::Relaxed));''')
