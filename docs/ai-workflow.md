# AI workflow notes

Working rules for using agents and models on OCR work.

- Write the claim and the decision it changes before measuring. Report the run count, the range and the limiter.
- Compare against pinned output from the old code in `/tmp/dharmasastra-triage/`, never from memory.
- Check the evaluation pages after any change to rendering, models or routing.
- Name every Colab session, pass `--timeout 900`, and stop only your own.
- Compare gray pixels, since PPM and PNG decode to gray one level apart in OpenCV, which changed OCR on degraded scans.
- Cache nothing in the repo. Commit one verified unit at a time, with tests passing.
