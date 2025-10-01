# Voice and Speech Monitoring Application for Clinical Populations
## Project Proposal Document

---

## 1. Project Overview

### 1.1 Project Title
**Intelligent Voice Monitoring System for Stroke and Clinical Populations:**

### 1.2 Authors (Team Members)
- Monika Prajapati - Role TBD
- Prinsa - Role TBD
- Sakshi Shrestha - Role TBD

### 1.3 Project Type
**Mobile Health Application Development with Machine Learning Integration**

Board View of Project
This project combines:
- Signal processing and acoustic analysis
- Machine learning for clinical decision support
- Healthcare data management and visualization

### 1.4 Problem Statement
Patients suffering from different diseases ften experience speech and voice disorders that require continuous monitoring and intervention. Current clinical assessments are:
- **Infrequent**: Patients typically see clinicians only during scheduled appointments
- **Subjective**: Rely heavily on patient self-reports and periodic clinical evaluations
- **Resource-intensive**: Require specialized equipment and trained speech-language pathologists
- **Limited in scope**: Miss day-to-day variations and gradual changes in voice quality

This gap in continuous monitoring can delay intervention, reduce treatment effectiveness, and diminish patient outcomes. There is a critical need for an accessible, objective, and continuous voice monitoring solution that can:
1. Track voice parameters longitudinally
2. Detect clinically meaningful changes early
3. Provide actionable insights to both patients and clinicians
4. Enable remote monitoring and telehealth integration

### 1.5 Motivation
The motivation for this project stems from several key factors:

**Clinical Need**: Voice disorders significantly impact quality of life, affecting communication, employment, and social interactions. Early detection of voice changes can enable timely interventions and prevent deterioration.

### 1.6 Literature Review

#### 1.6.1 Voice Acoustic Parameters for Pathology Detection

**Study 1: Screening of Voice Pathologies (Cantor-Cutiva et al., 2023)**

This comprehensive study analyzed the Perceptual Voice Qualities Database (PVQD) with 259 speakers to identify which acoustic parameters best differentiate pathological from healthy voices.

**Key Findings:**
- **Individual Parameters**: CPPS (Cepstral Peak Prominence Smoothed), shimmer, HNR (Harmonics-to-Noise Ratio), and jitter showed the best predictive capabilities with AUCs ranging from 0.69 to 0.74
- **Combined Approach**: Principal Component Analysis (PCA) identified four principal components explaining 77% of variance
- **PC1 (Strongest Predictor)**: Combined five parameters (PPE, shimmer, jitter, CPPS, HNR) with AUC ≈ 0.71 and sensitivity of 0.80
- **Pathology-Specific Patterns**: Different voice disorders showed distinct acoustic signatures:
  - Adductor spasmodic dysphonia: Highest PC1 values (voice instability)
  - Vocal fold paresis: Lowest PC2 values (pitch characteristics)
  - Reinke's edema: Lowest PC3 values (intensity/spectral characteristics)
  - Parkinson's disease: Highest PC4 values (vocal stability measures)

**Methodological Strengths:**
- Large, diverse database with multiple voice pathologies
- Validated recording protocols (44.1 kHz, 32-bit, standardized distance)
- Both sustained phonation and connected speech samples
- Robust statistical methods including ROC analysis and PCA

**Clinical Implications:**
- The five-parameter combination (PC1) offers a practical screening tool
- Different pathologies may require different parameter sets for optimal detection
- Regular monitoring with these parameters could track treatment progress

#### 1.6.2 Voice Acoustic Parameters and Vocal Fatigue

**Study 2: Colombian College Professors Study (Cantor-Cutiva et al., 2020)**

This cross-sectional study examined 27 college professors to identify acoustic parameters associated with self-reported vocal fatigue.

**Key Findings:**
- **Fundamental Frequency (f0)**: Significantly increased with vocal fatigue
  - Males: 138.2 Hz (with fatigue) vs 122.3 Hz (without fatigue)
  - Females: 228.7 Hz (with fatigue) vs 188.9 Hz (without fatigue)
- **SPL Standard Deviation**: Significantly decreased with vocal fatigue (8.7 dB vs 10.2 dB)
- **Discriminatory Value**: 
  - f0 showed fair-to-moderate discrimination (AUC = 0.7 for males, 0.8 for females)
  - Suggested cut-offs: ~125 Hz for males, ~200 Hz for females
- **Clinical Interpretation**: Lower SPL variability suggests reduced vocal control and adaptation with fatigue

**Limitations Identified:**
- Small sample size (n=27)
- Cross-sectional design (no longitudinal data)
- Limited to connected speech (no sustained vowel analysis)
- Only three acoustic parameters examined

**Recommendations for Future Work:**
- Include sustained vowel tasks for jitter/shimmer/HNR analysis
- Implement longitudinal monitoring
- Expand sample size
- Combine multiple acoustic parameters

#### 1.6.3 Synthesis and Application to Current Project

**Convergent Evidence:**
1. **Core Parameter Set**: Both studies support monitoring fundamental frequency, CPPS, jitter, shimmer, HNR, and PPE
2. **Individual Variability**: Absolute thresholds perform poorly; relative changes from individual baselines are more informative
3. **Multi-Parameter Approach**: Combinations of parameters outperform individual metrics
4. **Longitudinal Need**: Cross-sectional studies have limitations; continuous monitoring addresses this gap

**Gaps in Existing Research:**
- Limited smartphone/mobile device validation
- Few studies on stroke-specific voice changes
- Lack of integrated patient-clinician monitoring platforms
- No standardized protocols for remote voice assessment
- Limited data on day-to-day variability in clinical populations

**Competitive/Related Technologies:**
- Voice analysis software (PRAAT, CSL) - laboratory/clinic-based, not mobile
- General speech recognition apps - not designed for clinical monitoring
- Some emerging telehealth platforms - limited acoustic analysis capabilities

---

## 2. Dataset Overview

### 2.1 Primary Training Dataset
**Perceptual Voice Qualities Database (PVQD)**
- **Size**: 296 total participants (259 used in analysis after filtering)
  - 144 participants with voice disorders (56%)
  - 115 participants with normal voices (44%)
- **Demographics**: Mean age 49.9 years (females), 50.2 years (males)
- **Recording Specifications**:
  - Sample rate: 44,100 Hz
  - Bit depth: 32-bit
  - Format: WAV
  - Microphone: Condenser microphone at standardized distance
  - System: Computerized Speech Lab
- **Voice Tasks**:
  - Sustained phonation of /a/ and /i/ vowels
  - Six CAPE-V assessment sentences
  - Individual sentence recordings
  - Composite sample of all sentences (9 samples per participant)

### 2.2 Voice Pathologies Represented
The PVQD includes diverse pathologies:
1. Adductor spasmodic dysphonia (n=4)
2. Vocal fold atrophy (n=18)
3. Vocal fold lesions (nodules, polyps, cysts) (n=31)
4. Muscle tension dysphonia (n=39)
5. Parkinson's disease (n=4)
6. Reinke's edema (n=6)
7. Unilateral vocal fold paralysis (n=31)
8. Vocal fold paresis (n=6)
9. Vocal fold scarring (n=5)

**Feature Extraction**:
   - Fundamental frequency (f0) and standard deviation
   - Jitter (cycle-to-cycle frequency perturbation)
   - Shimmer (cycle-to-cycle amplitude perturbation)
   - Harmonics-to-Noise Ratio (HNR)
   - Cepstral Peak Prominence Smoothed (CPPS)
   - Pitch Period Entropy (PPE)
   - Alpha ratio (spectral measure)
   - Sound Pressure Level (SPL) and standard deviation


   ### 3.2 Acoustic Analysis Methodology

#### 3.2.1 Core Algorithms

**1. Fundamental Frequency (f0) Estimation**:
- Algorithm: Autocorrelation-based (similar to PRAAT)
- Pitch floor: 50 Hz (males), 70 Hz (females)
- Pitch ceiling: 350 Hz (males), 450 Hz (females)
- Outputs: Mean f0, f0 SD, f0 range

**2. Perturbation Measures**:
- **Jitter**: Local cycle-to-cycle frequency variation
  - Formula: Average absolute difference between consecutive periods / average period
- **Shimmer**: Local cycle-to-cycle amplitude variation
  - Formula: Average absolute difference between consecutive peak amplitudes / average amplitude

**3. Harmonics-to-Noise Ratio (HNR)**:
- Measures periodicity vs. noise in voice signal
- Computed using autocorrelation method
- Typical range: 0-30 dB (higher = more harmonic)

**4. Cepstral Peak Prominence Smoothed (CPPS)**:
- Measures prominence of cepstral peak
- More robust to noise than CPP
- Reflects overall voice quality and periodicity

**5. Pitch Period Entropy (PPE)**:
- Measures irregularity in pitch periods
- Higher values indicate more aperiodicity
- Useful for detecting voice instability

**6. Alpha Ratio**:
- Ratio of acoustic energy above vs. below 1000 Hz
- Indicator of breathiness
- Formula: SPL(1-5 kHz) - SPL(50 Hz-1 kHz)

### 3.3 Machine Learning Approach

#### 3.3.1 Phase 1: Rule-Based Baseline
**Objective**: Establish simple, interpretable monitoring system

**Approach**:
1. Compute z-scores for each parameter relative to patient baseline
2. Calculate PC1-like combined score using weights from literature:
   - PC1 = w1×PPE + w2×shimmer + w3×jitter + w4×CPPS + w5×HNR
   - Weights derived from PCA (Cantor-Cutiva et al., 2023)
3. Flag sessions where:
   - Any individual parameter z-score > 2
   - Combined score exceeds threshold (calibrated on training data)
   - Trend shows consistent deterioration over 3+ sessions

**Advantages**: Interpretable, clinically transparent, requires minimal training data

#### 3.3.2 Phase 2: Supervised Machine Learning
**Objective**: Improve prediction accuracy with labeled data

**Models to Evaluate**:
1. **Logistic Regression** (baseline)
   - Interpretable coefficients
   - Handles continuous and categorical features
   - Regularization (L1/L2) to prevent overfitting

2. **Random Forest**
   - Handles non-linear relationships
   - Feature importance ranking
   - Robust to outliers
   - Less prone to overfitting than single decision tree

3. **Gradient Boosting (XGBoost/LightGBM)**
   - State-of-the-art performance on tabular data
   - Handles missing values
   - Built-in feature selection

4. **Neural Network** (if sufficient data)
   - 2-3 hidden layers
   - Dropout for regularization
   - Only if n > 1000 labeled samples

**Features**:
- Acoustic parameters (11 features from studies)
- Temporal features (time since stroke, session number)
- Demographic features (age, gender)
- Patient-reported outcomes
- Change from baseline (delta features)

**Target Variable**: "Clinically meaningful change" (binary or ordinal)
- Defined by SLP rating or validated scale (e.g., Voice Handicap Index change > 10 points)

**Training Strategy**:
- Train-validation-test split: 60%-20%-20%
- Cross-validation for hyperparameter tuning
- Stratification by pathology type
- Address class imbalance (if present) using SMOTE or class weights

**Evaluation Metrics**:
- AUC-ROC (primary metric)
- Sensitivity and specificity at optimal threshold
- Positive/negative predictive value
- Confusion matrix
- Calibration plot (predicted vs. actual probabilities)