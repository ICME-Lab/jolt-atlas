// Instrument only the thread driving the public duplex. Every work interval
// includes its own sponge costs, so subtract those before combining timings.
extern crate std;
use std::{cell::RefCell, time::Instant};
#[derive(Default)]
struct Meter {
    on: bool,
    clock: bool,
    work: bool,
    calls: [[u64;8];2],
    logs: std::vec::Vec<std::string::String>,
}
std::thread_local!{static MET:RefCell<Meter>=RefCell::default();}
pub fn begin(clock:bool){
    MET.with(|m|*m.borrow_mut()=Meter{on:true,clock,..Meter::default()});
}
pub fn finish(label:&str){
    MET.with(|m|{
        let a=m.take();
        for s in a.logs {std::eprintln!("{s}")}
        for (i,row) in a.calls.iter().enumerate(){std::eprintln!("duplex,{label},{i},{row:?}")}
    });
}
pub fn enter()->Option<Instant>{
    MET.with(|m|m.borrow().clock.then(Instant::now))
}
pub fn count(k:usize,n:usize,p:u64,t:Option<Instant>){
    let ns=t.map_or(0,|z|z.elapsed().as_nanos() as u64);
    MET.with(|m|{
        let mut m=m.borrow_mut();
        if !m.on{return}
        let w=m.work as usize;
        let a=&mut m.calls[w];
        a[k]+=1;
        a[k+1]+=n as u64;
        a[k+2]+=p;
        a[k+3]+=ns;
        if !m.work && (n==32 || n>=4096) {
            m.logs.push(std::format!("message,{k},{n},{p},{ns}"));
        }
    })
}
pub struct Span(&'static str,Instant);
pub fn span(name:&'static str)->Span { Span(name,Instant::now()) }
impl Drop for Span {
    fn drop(&mut self){
        let ns=self.1.elapsed().as_nanos();
        MET.with(|m|if m.borrow().on{m.borrow_mut().logs.push(std::format!("phase,{},{ns}",self.0))});
    }
}
pub fn start_work()->Instant{
    MET.with(|m|m.borrow_mut().work=true);
    Instant::now()
}
pub fn end_work(t:Instant,what:impl core::fmt::Debug,bits:u32,nonce:u64,preview:bool){
    let ns=t.elapsed().as_nanos();
    MET.with(|m|{
        let mut m=m.borrow_mut();
        m.work=false;
        m.logs.push(std::format!("work,{preview},{bits},{nonce},{ns},{what:?}"));
    })
}
