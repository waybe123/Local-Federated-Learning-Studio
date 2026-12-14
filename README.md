# Local Federated Learning Studio

![Network operations](screen.png)

A sequential CPU simulation on one computer. Pick Digits, Iris or import CSV with finite numeric features and a target column. Scale your features to small values. Select 2–32 clients, partition and start rounds. Inspect clients, compare modes and export the partition, training CSV, JSON, HTML, Markdown and global NPZ from History. To continue a global checkpoint enter the run ID under Resume with identical inputs and a higher round count. For comparable runs reset Resume. Overrides use JSON as shown in the UI. Sample cap 0 uses every assigned row.

```mermaid
flowchart LR
 Split --> Clients
 Coordinator -->|global weights| Clients
 Clients -->|weights and sample counts| Aggregate --> Coordinator
 Coordinator --> Test
```

## Simulation protocol

A seeded stratified test split is held out before assigning clients. IID splits shuffled indices evenly. Label skew splits label-sorted indices. Unequal uses Dirichlet proportions for sizes. Dirichlet draws proportions per class, then repairs empty clients by transferring a sample. Fraction selects a random subset before dropout and per-client availability. Local SGD uses logistic regression, a 48-unit MLP or a small CNN for 64-feature images.

FedAvg computes sum(n_i w_i) / sum(n_i) over participating clients. FedProx adds mu/2 times the squared distance to the broadcast parameters to each local loss. The aggregation function accepts only counts and tensors. Data remains accessible within the simulation process. Model updates can leak information. No differential privacy, secure aggregation or isolation guarantee. Centralized mode explicitly pools training rows. Local-only retains separate models and reports the unweighted mean of their test metrics. Neither baseline simulates traffic.

## Results and limits

[Six CPU runs](benchmark.json) on Digits, MLP, five clients, 10 rounds, full participation. Centralized accuracy 94.72%, local-only mean 71.78%, IID FedAvg and FedProx 84.17%. Dirichlet alpha 0.3 gave 74.17% and 73.33% respectively. Unequal last batches raised total steps from 450 to 470. Each federated run estimated 1,544,600 bytes from full NPZ weight payloads both ways, excluding transport overhead. This is not measured throughput. Round tests are descriptive and never control training. Repeated manual selection on them risks bias. The client inspector shows training accuracy. Very brief events can fall between polls. Local-only has no global checkpoint. No MNIST downloads, FedSGD or actual remote networking.

## Installation and use

Download the Windows x64 ZIP from Releases. Extract completely to a short writable path such as C:\Studios. Run the named executable, keep its console open and use the browser tab. The first launch may take a minute. No pip, Node.js or cloud service is needed. Exit shuts down the session after training has stopped. Tested on Windows 11 x64, Windows 10 unverified.

## Architecture

The .NET Framework launcher starts the bundled Python interpreter. studio.py serves a single static HTML client on a random loopback port. A worker runs engine.py, with cooperative cancellation and JSON experiment storage under runs/. Use History & export for raw configuration, reports and artifacts. CPU and resident RAM are sampled on request. Timing depends on warm-up and concurrent workloads.

## Development

Use Python 3.11 x64. Install requirements.txt with pip (add --extra-index-url https://download.pytorch.org/whl/cpu for CPU torch). Run python test.py for benchmarks or python studio.py for local use. The browser uses plain JavaScript with no compile step. For packaging use the official Python 3.11.9 Windows x64 embeddable ZIP. Keep the original as py.zip in the extracted runtime, enable import site in python311._pth, bootstrap pip and install the pinned dependencies there. From this directory run ./build.ps1 C:\path\to\runtime\python.exe in PowerShell. Run smoke.py using a separate Python with Playwright and Microsoft Edge installed, passing the extracted portable directory as argument. See SECURITY.md and THIRD_PARTY.md.
