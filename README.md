# hopper

Blindfolded tabular ML classifier predicting multiple-choice answer patterns (`A`, `B`, `C`, `D`) on LLM-generated physics exams (600 questions across 3 independent sessions: `Set A`, `Set B`, `Set C`).

> **Core Finding:** Without reading any semantic physics text, **Standard V2 (`XGBoost depth=3`)** achieves **40.67% ± 0.47% overall accuracy** across 3-Fold Leave-One-Set-Out (LOSO) CV (**+15.67% over the 25.00% random baseline**, **+7.34% over the 33.33% majority-class baseline**), and **48.09% accuracy on conceptual/theory questions** (peaking at **56.76%** on Set A Theory).

## Ablation Study

Evaluated across 600 questions (`235` Theory `t`, `365` Calculation `c`). Detailed logs are saved in `reports/baseline_metrics.txt`, `reports/v4_metrics.txt`, and `reports/hybrid_metrics.txt`.

| Model / Tier | Features / Policy | 5-Fold CV | 3-Fold LOSO Mean | LOSO Theory (`t`) | LOSO Calc (`c`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Random Baseline | Uniform 4-class guess | 25.00% | 25.00% | — | — | Chance baseline |
| Majority-Class Baseline | Always predict `C` | 33.33% | 33.33% | 37.87% | 30.41% | `C` = 200/600 overall |
| `longest_opt` Heuristic | Single longest option (non-TIE, `334/600`) | 30.24% *(all)* | — | 45.64% *(all)* | 8.63% *(all)* | Strong on Theory, fails on Calc |
| **V1 (Stem Only)** | `question_length`, `question_type` | 32.50% *(80/20)* | 38.00% *(Set C)* | — | — | Baseline stem signal |
| **V2 (Option Length Ratios — Winner)** | **Stem + `len_A..D`, `mean_opt_len`, `len_spread`, `len_ratio_A..D`, `longest_opt`, `shortest_opt` (`XGB depth=3`)** | **39.50% ± 2.92%** | **40.67% ± 0.47%** | **48.09%** *(56.76% peak Set A)* | **35.89%** | **Best generalization; saved to `models/hopper_v0_best.joblib`** |
| **V3 (Modulo / Sequence)** | V2 + `question_num`, `mod_8`, `mod_4` | 40.00% *(80/20)* | 36.50% *(Set C)* | — | — | Overfits sequence position |
| **V4 (Punctuation / Digits / Z-Score)** | V2 + `len_z_A..D`, `digits_A..D`, `has_decimal_A..D`, `has_minus_A..D`, `punct_A..D`, `is_unique_precision_A..D` | 37.00% ± 1.80% | 38.00% ± 1.08% | — | — | Extra sparse cues add variance (`-2.67%` LOSO vs. V2) |
| **Hybrid V2 (B/C Mask on Calc)** | Standard V2 + mask `A`/`D` on `c` (`B` if `P(B) >= P(C)` else `C`) | 38.00% ± 3.86% | 38.50% ± 0.41% | 48.09% | 32.33% | Hurt Calc accuracy (`A` is 24.1% of `c` answers) |

## Mock Exam Scorecard (Unseen Set C — 200 Questions)

Live blindfolded simulation (`scripts/take_exam.py`) trained strictly on **Set A + Set B (400 questions)** and administered on **Set C (200 unseen questions, Q1–Q200)** with zero text or data leakage (`reports/set_c_exam_scorecard.txt`):

| Metric | Score | Comparison / Notes |
| :--- | :--- | :--- |
| **Final Exam Score** | **80 / 200 (40.00%)** | **+30 questions (+15.00%)** over Random Guessing (`50 / 200 = 25.00%`) |
| **Theory (`t`) Sub-Score** | 33 / 83 (39.76%) | Conceptual questions in Set C |
| **Calculation (`c`) Sub-Score** | 47 / 117 (40.17%) | Calculation questions in Set C |
| **High-Confidence Picks (`>= 45%`)** | **31 / 72 (43.06%)** | `36.0%` coverage (**48.78%** on Theory `20/41`, `35.48%` on Calc `11/31`) |

## Project Structure

```text
hopper_v0/
├── Training_data/
│   ├── raw/                        # Raw .docx exam files (ignored by git)
│   └── refined/
│       └── claude_physics_dataset.csv
├── scripts/
│   ├── parse_raw_docs.py           # Parses .docx exams into tabular CSV
│   ├── train.py                    # Trains & benchmarks Standard V2 vs. Hybrid V2
│   ├── predict.py                  # Interactive Mode 2 Quick-Describe chat CLI
│   └── take_exam.py                # Simulates Set C mock exam with zero leakage
├── models/
│   └── hopper_v0_best.joblib       # Saved Standard V2 XGB (depth=3) pipeline (ignored by git)
├── reports/
│   ├── baseline_metrics.txt        # V1/V2/V3 80/20 & Set C holdout results
│   ├── v4_metrics.txt              # V2 vs. V4 5-Fold & 3-Fold LOSO results
│   ├── hybrid_metrics.txt          # Standard V2 vs. Hybrid V2 ablation report
│   └── set_c_exam_scorecard.txt    # Unseen Set C 200-question mock exam scorecard
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup Instructions

1. Create and activate a Python virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   or on newer pip versions:
   ```
   pip3 install -r requirements.txt
   ```
  
   ## For more setup instructions for macOS look at the bottom
## Usage

1. **Parse raw `.docx` exam files** into `Training_data/refined/claude_physics_dataset.csv`:
   ```bash
   .venv/bin/python scripts/parse_raw_docs.py
   ```

2. **Train and evaluate the model**, saving Standard V2 (`XGB depth=3`) to `models/hopper_v0_best.joblib` and writing `reports/hybrid_metrics.txt`:
   ```bash
   .venv/bin/python scripts/train.py
   ```

3. **Launch the Interactive Quick-Describe Chat CLI** (`You: ` prompt):
   ```bash
   .venv/bin/python scripts/predict.py
   ```
   Type `help` for examples or `exit` / `quit` to stop. Example prompts:
   - `theory, C is much longer than the others`
   - `calc, lengths 5 5 5 5`
   - `theory, A is longest`
   - `stem 120, lengths 40 45 95 42`

4. **Simulate the unseen Set C mock exam** (trained strictly on Set A + Set B) and generate `reports/set_c_exam_scorecard.txt`:
   ```bash
   .venv/bin/python scripts/take_exam.py
   ```



## APPENDIX A: INSTALLING TOOLS YOU NEED FOR SETUP(FOR MACOS)

   1. **Installing command line developer tools**
      run this command, it will install command line developer tools(not the whole Xcode):
      ```bash
      xcode-select --install
      ```
      alternatively, if you plan to develop applications for macOS, you can install the full Xcode from apple's official online website. it is like 40 gigabytes or what. you probably don't need it
   3. **Installing brew**
      run this command: 
      ```bash
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
      ```
   4. **Installing python**
      run this command, DO NOT run it with sudo elavation:
      ```bash
      brew install python
      ```
      verify with
      ```bash
      python3 --version
      ```
   6. **Installing pip**
      pip should come with the python installer verify it by running:
      ```bash
      pip3 --version
      ```
      if pip is not there install it via, or else skip:
      ```bash
      python3 -m ensurepip --upgrad
      ```
      Once installed, update pip to its latest version:
      ```bash
      python3 -m pip install --upgrade pip
      ```
      (Note: If you have multiple Python versions installed—such as Python 3.12 alongside Python 3.14—target the specific version       directly, such as python3.12 -m ensurepip --upgrade.)
   7. ** Install all dependencies except xgboost**
      run this command, DO NOT use sudo elavation:
      ```bash
      pip3 install pandas python-docx scikit-learn joblib
      ```
   8. **Installing libomp**
      on macOS to run xgboost you need libom, first try installing it via brew:
      ```bash
      brew install libomp
      ```
      if it does not work, install macports(no letters will come out when you type your administrator password):
      ```bash
      sudo xcodebuild -license accept
      ```
      then download and build macports(same thing about sudo commands):
      ```bash
      curl -O https://distfiles.macports.org/MacPorts/MacPorts-2.12.7.tar.bz2
      tar xf MacPorts-2.12.7.tar.bz2
      cd MacPorts-2.12.7/
      ./configure
      make
      sudo make install
      ```
      then update your shell path:
      ```bash
      echo 'export PATH="/opt/local/bin:/opt/local/sbin:$PATH"' >> ~/.zprofile
      source ~/.zprofile
      ```
      *(Note: If you use Bash, replace ~/.zprofile with ~/.bash_profile in both commands.)*
      after that, verify:
      ```bash
      sudo port -v selfupdate
      port version
      ```
      and finally, remove the installer:
      ```bash
      cd .. && rm -rf MacPorts-2.12.7 MacPorts-2.12.7.tar.bz2
      ```
   9. **Install Xgboost**
       you've gone a long way, now final step, run:
      ```bash
      pip3 install xgboost
      ```
      
## APPENDIX B: WARRANTY
Please do not use this model to do your homework unless you want to get something like 50%. This model is trained on claude data and only claude data, so even if you teacher uses chatGPT or gemini to make the homework, you will probably get an even lower score. 
I am not responsible if you use this model to do your work and gets an F on the report card, you should probably use your own brain.
This project is for fun only and is used to demostrate the repetetive patterns in even fronteir large language models.
