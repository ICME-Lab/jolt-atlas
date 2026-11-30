#![cfg(target_os = "macos")]
use akita_gpu_prover::{Metal, Segment, MODULUS};

// Golden transcript vectors use independent integer arithmetic and hashlib's
// SHAKE256. They cover one round and both unbound and multi-group reductions.
#[test]
fn jointly_reduces_products_and_matches_independent_transcript() {
    let metal = Metal::new().unwrap();
    check(
        &metal,
        1,
        1,
        594,
        &[[340282366920938463463374607427473265434, 663]],
        &[[
            151005707745022583951131181540693287495,
            66591169004668585373258234542647657991,
        ]],
    );
    check(
        &metal,
        5,
        3,
        340282366920938463463374607427473222695,
        &[
            [36452, 340282366920938463463374607427473259360],
            [
                274544688282533079005783021671489115932,
                183085715459331158796297504802583743383,
            ],
            [
                296833692022775698838042062326584901441,
                62984845655157865145809186905806692180,
            ],
            [
                318590696186959147839628112780308484184,
                284877662157716664575313568223315949153,
            ],
            [
                21099653142781188299682627431384026583,
                4111903075388123865683403950784239152,
            ],
        ],
        &[
            [
                235522728057412219312725739452363195750,
                307856481607475625849512363800001968525,
            ],
            [
                31324370092405344322825513378447085942,
                99588295208808572403414617793660760894,
            ],
            [
                16564111191852240435661988221093656977,
                87856203945996030724624597708045048091,
            ],
        ],
    );
    check(
        &metal,
        10,
        4,
        340282366920938463463374607427452757053,
        &[
            [53054414, 340282366920938463463374607427414132483],
            [
                331410544624746575592967646487670240067,
                100893528569643577288037232218187551877,
            ],
            [
                222530639843645190816716910826088059159,
                280022538674410100650088165360712291372,
            ],
            [
                43862497248132590922090893406301209661,
                90366285676562619087302905006888777482,
            ],
            [
                97091798105954946500056030945966820192,
                302104541843557882777175969029302435411,
            ],
            [
                329310556814950826288722308562538353301,
                220334251380970725436874289520335349752,
            ],
            [
                273607958289029246988456911774377302410,
                161756506395507267324863659406378910108,
            ],
            [
                7527703547221816761392850093911125229,
                82019907468944228362559340612800145262,
            ],
            [
                104950085531736752020195562042942388001,
                186153170602629879068742413225842840080,
            ],
            [
                191177797860512165614920728417261376693,
                301493379341715521355118415748057479100,
            ],
        ],
        &[
            [
                322252158040784729310612397211016509788,
                188919435650025950050186745258822002934,
            ],
            [
                222923979064454036649764252326428037322,
                41510383786679531001260615044750217591,
            ],
            [
                200047642715614615639453670100666233701,
                236018240445513865164727148469001572902,
            ],
            [
                71916944649583033203463002722709771738,
                139114501512104207177837602309908403242,
            ],
        ],
    );
}
fn check(
    metal: &Metal,
    bits: usize,
    terms: usize,
    claim: u128,
    messages: &[[u128; 2]],
    evaluations: &[[u128; 2]],
) {
    let tokens = 1 << bits;
    let left: Vec<_> = (0..terms)
        .flat_map(|k| (0..tokens).map(move |i| ((i * 13 + k * 3) % 23) as i32 - 11))
        .collect();
    let right: Vec<_> = (0..terms)
        .flat_map(|k| (0..tokens).map(move |i| ((i * 17 + k * 7) % 37) as i32 - 18))
        .collect();
    let anchor: Vec<_> = (0..bits)
        .map(|j| [0, 1, MODULUS - 9, 7, 2][j % 5])
        .collect();
    let scales: Vec<_> = (0..terms)
        .map(|k| if k % 2 == 0 { 3 } else { MODULUS - 4 })
        .collect();
    let mut segment = Segment {
        statement_digest: [43; 32],
        anchor: &anchor,
        coefficients: &scales,
        left: &left,
        right: &right,
        claim,
    };
    let proof = metal.reduce(&segment).unwrap();
    assert_eq!(proof.coefficients, messages);
    assert_eq!(proof.evaluations, evaluations);
    segment.claim = (segment.claim + 1) % MODULUS;
    assert!(metal.reduce(&segment).is_err());
}
#[test]
#[ignore = "Metal segment timing"]
fn measure_segment() {
    let metal = Metal::new().unwrap();
    let (bits, terms) = (14, 16);
    let tokens = 1usize << bits;
    let left = vec![2; tokens * terms];
    let right = vec![3; tokens * terms];
    let anchor = vec![5; bits];
    let weights = vec![1; terms];
    let segment = Segment {
        statement_digest: [43; 32],
        anchor: &anchor,
        coefficients: &weights,
        left: &left,
        right: &right,
        claim: 6 * terms as u128,
    };
    let mut samples = Vec::new();
    for trial in 0..6 {
        let proof = metal.reduce(&segment).unwrap();
        if trial != 0 {
            samples.push(proof.elapsed);
        }
        assert_eq!(proof.evaluations, vec![[2, 3]; terms]);
    }
    samples.sort_unstable();
    eprintln!(
        "segment wall median: {:?}, samples: {:?}",
        samples[2], samples
    );
}
