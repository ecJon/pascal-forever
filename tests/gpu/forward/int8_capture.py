#!/usr/bin/python3
"""int8_capture.py -- in-process capture driver for the captured-tensor replay
protocol of docs/pascal-int8-gemm-design.md §7 (the §8 "decisive measurement").

It replicates $SITE/bin/sglang byte for byte in behavior:

    #!/usr/bin/python3
    import sys
    from sglang.cli.main import main
    if __name__ == '__main__':
        sys.argv[0] = sys.argv[0].removesuffix('.exe')
        sys.exit(main())

and is launched by tests/gpu/forward/int8_capture.sh as
`$LAYER/scripts/vf tests/gpu/forward/int8_capture.py generate --model-path ...`
-- the same program class under the vf layer as the verified runner
(`/home/ecjon/code/sgsite/runs/qwen-image-40step.sh` execs
`vf $SITE/bin/sglang generate ...`; bin/sglang IS this three-line python
script), with the same CLI arguments and child environment.

The capture hooks are NOT installed here: they come from
tests/gpu/forward/int8_capture_site/sitecustomize.py, which `site` imports in
this interpreter AND in the multiprocessing-spawn scheduler children that
sglang launches (runtime/launch_server.py:143) -- a patch made in this process
would not reach those children, but PYTHONPATH does. See that file's header
for the hook design, dump format and sampling plan. Its behavior is passive:
read tensors, dump bits, count calls.

/tmp glue expected by this driver (documented here as the capture protocol):
  INT8_CAPTURE_OUT   dump directory (default /tmp/int8-capture/<tag>)
  INT8_CAPTURE_TAG   run tag (bf16plain | fullopt)
  INT8_CAPTURE_PLAN  optional JSON overriding the default sampling plan
PNG output goes to --output-path (same argument the verified runner passes);
the dumps land in INT8_CAPTURE_OUT. Nothing under /home/ecjon/code/sgsite is
read except the site package itself; nothing there is written.
"""
import sys

from sglang.cli.main import main

if __name__ == '__main__':
    sys.argv[0] = sys.argv[0].removesuffix('.exe')
    sys.exit(main())
