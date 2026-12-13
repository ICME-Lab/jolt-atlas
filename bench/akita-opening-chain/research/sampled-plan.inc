// Run a detached W + input masks sizing exercise. Preserve the verifier's
  // own codes, original table chains and verdict. The new projection and PCS
  // have separate errors, outside this check.
  if (!L.one_time && L.matrix_rows == 3076096) {
    // The verifier forks one process per stage. Record one complete report.
    if (FILE *report = fopen("/tmp/own-summary", "wx")) {
      const auto saved = why;
      auto try_group = [&](bool original, bool keep_tail) {
        why = saved;
        TestSizes test = x.own;
        auto local = codes;
        auto shape = S;
        auto input = x.input;
        const u64 rows = 2 + (original ? 3 : 2) * s.samples;
        const char *mode = original ? "original" : keep_tail ? "detached-retained" : "detached-resized";
        if (!original) {
          unsigned nk, nh;
          lin_group_bits({&input.shape, &shape.w}, nk, nh);
          auto g = shape_of("own", L.own, nk, true);
          g.h = nh;
          bool served = false;
          test = TestSizes{};
          for (int n = 0; n < 33; n++) {
            auto last = test.t;
            const u64 tails = keep_tail ? (split ? x.omega.t : x.folded.t) + L.requests * x.own.t : last;
            if (!size(g, request, tails, keep_tail ? x.own.t : last, rows, test, served)) break;
            if (last == test.t) break;
            if (n == 32) why = "did not converge";
          }
          if (!why.empty() || !served || !solve_test(s, request, L.own, test, why)) {
            fprintf(report,"sizing mode=%s admitted=0 group=%d reason=%s\n",mode,int(served),why.c_str());
            return;
          }
          shape.test_own = iopp_stages(test.stages, local);
          shape.w.code = shape.test_own[0].code;
          shape.own_mask_code = shape.w.mask_code = input.shape.mask_code = shape.test_own[0].mask_code;
        }
        if (iopp_fault(local,shape.test_own,s.samples) || iopp_sized_fault(local,shape.test_own,test.stages)) abort();
        std::vector<OracleNotice> w{OracleNotice{shape.w, shape.w_leaf_class}};
        if (shape.masks_ahead) w.push_back(fold_mask_notice(lin_fold_shape(shape.test_own, shape.w_leaf_class)));
        auto trees = tree_sizes(local, {input});
        auto wt = tree_sizes(local, w);
        trees.insert(trees.end(), wt.begin(), wt.end());
        if (original) {
          TreeSize omega = tree_sizes(local, lin_message_omega(shape))[0];
          omega.from_another_chain = true;
          trees.push_back(omega);
        }
        Plan first(s), second(s);
        first.begin_scope(request);
        second.begin_scope(request);
        plan_send(first, "W", {SampleSize{Send::cube(local,shape.w).bits, {test.stages[0].g}}}, unsigned(wt.size()));
        plan_seal(first, "first");
        plan_chain_start(second, "second", true);
        plan_iopp(second, "own", test.stages, trees, rows, shape.masks_ahead ? 0 : 1, shape.choice.masks_ride);
        auto one = first.finish(), two = second.finish();
        if (!original && !keep_tail) {
          FILE *params = fopen("/output/parameters", "w");
          if (!params) abort();
          fprintf(params,"%u %u %u %u %u %u %u %u %u %zu\n",
            unsigned(s.target),unsigned(s.samples),unsigned(s.salt_bytes),
            unsigned(shape.w_rows_high),unsigned(shape.choice.masks_ride),
            L.own.log_n,L.own.log_ell,L.own.mask_log_n,L.own.mask_log_ell,L.own.stages.size());
          for (auto a:L.own.stages) fprintf(params,"%u %u %u %u\n",a.k,a.h,a.log_n,a.mask_log_n);
          for (auto &a:s.work) fprintf(params,"%u %u %u\n",a[0],a[1],a[2]);
          for (auto &r:two->rounds_) if (r.draw_positions)
            fprintf(params,"%llu %u\n",(unsigned long long)r.draw_positions,r.work_bits);
          if (fclose(params)) abort();
        }
        fprintf(report,"sizing mode=%s target=%u samples=%u instances=%llu k=%u h=%u mask_rows=%llu rows=%llu positions=%llu main_tail=%llu mask_tail=%llu stages=%zu trees=%zu send_ok=%d own_ok=%d send_cap=%llu own_cap=%llu own_expected=%.1f reason=%s %s\n",
          mode,unsigned(s.target),unsigned(s.samples),(unsigned long long)L.requests,
          test.group.k,test.group.h,(unsigned long long)input.shape.mask_rows,
          (unsigned long long)rows,(unsigned long long)test.t,(unsigned long long)test.group.main.r,
          (unsigned long long)test.group.mask.r,test.stages.size(),trees.size(),int(one->holds()),int(two->holds()),
          (unsigned long long)one->size_of(0).bytes,(unsigned long long)two->size_of(0).bytes,
          two->size_of(0).expected,one->why_not().c_str(),two->why_not().c_str());
      };
      try_group(true, false);
      try_group(false, true);
      try_group(false, false);
      why = saved;
      if (fclose(report)) abort();
    }
  }
