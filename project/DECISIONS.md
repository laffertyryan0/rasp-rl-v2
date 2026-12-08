# Owner decisions
- Initial research uses Tracr directly and one repository. No new framework, broad DSL or compiler until required by actual evidence.
- Local dependency installs, package repositories, isolated environments, public datasets and CPU experiments are authorized within provider/runner budgets. No new paid services, external compute, training credentials or paid Tinker experiments are authorized by this file.
- Tinker/Inkling 2 Mini is a candidate generator-training platform; confirm present availability and rates before any run. Owner approves separate training budget and credentials. No automatic paid fallback.
- Keep evaluation and reference functions independent of generated candidates; count total resource use. Never execute generated arbitrary Python. Use small validated expressions, bounded inputs and safe evaluation, not self-assessed correctness.
- Research mission, milestone gate, dependency manifest and existing test changes require review under the generic framework. Actual implementation changes can auto-merge only after independent tests.
