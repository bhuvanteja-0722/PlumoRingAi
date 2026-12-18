# PlumoRing AI — Deep Learning Presentation Speech and Viva

## 30-second project description

**PlumoRing AI is a wearable-health research prototype with a working PyTorch deep-learning model.** The model is a PyTorch residual multilayer perceptron trained on PhysioNet ICU chart data to score the dataset’s SepsisLabel early-warning target. It is not trained on ring signals and does not diagnose a person. The ring designs are concepts; the Deep Learning Lab page visualizes the actual network and explains its forward pass.

## Ready-to-deliver speech (about 5–7 minutes)

Good morning, Ma’am. We are Bhuvan Teja Ponakala, USN 1BM24AD039; N. M. Vijeyendranath, USN 1BM24AD028; and Bavisetti Maheswar, USN 1BM24AD011. Our guide is Assistant Professor Shruthi K. R. Our project is **PlumoRing AI: a deep-learning research prototype for wearable health exploration**.

The deep-learning objective is to build and demonstrate a neural network that learns patterns from health measurements and predicts a defined, disease-related dataset label. We also created an interactive smart-ring concept to communicate a possible future wearable application. The key research challenge is data: we do not have reliable ring readings paired with confirmed pulmonary diagnoses. Therefore, we chose a public ICU dataset with a documented target so that we could implement a real supervised deep-learning pipeline and evaluate it without claiming that ICU measurements came from our ring.

Our prediction experiment uses the PhysioNet/Computing in Cardiology Challenge 2019 dataset. It contains 40,336 patient files and approximately 1.55 million hourly chart rows. The target is the challenge’s **SepsisLabel early-warning window**, which marks up to six hours before clinician-recorded sepsis onset. This is the dataset label the model learns; it is not the same as diagnosing sepsis.

The model is a **multilayer perceptron, or MLP, implemented in PyTorch**. It receives one hourly row with 26 named fields, including heart rate, oxygen saturation, temperature, blood pressure, respiratory rate, selected laboratory values, and a few demographic or timing fields. We impute unavailable numeric values using medians calculated from training patients, standardize the values, and add a missingness indicator for every field. This gives 52 input values: 26 processed measurements plus 26 indicators that tell the network which original fields were missing.

The selected architecture is a 52-value input, a 128-unit stem with layer normalization and GELU, two residual blocks with skip connections, and a single output neuron. A sigmoid maps the output logit to a raw 0–1 score. Training uses AdamW with a learning rate of 0.0005, weight decay of 0.0001, weighted binary cross-entropy with positive-class weight 3, batches of 4,096, and five epochs. The output is not a calibrated probability.

In the Deep Learning Lab page, I first click “Grow network.” The diagram starts dormant, then the input nodes, projection stem, residual-block representation, connections, and output appear in sequence. This makes the forward pass visible. The input features enter the network, the stem projects them through learned weights, GELU adds nonlinearity, and two residual blocks refine the representation using skip connections before the output produces a dataset-label score. During training, the predicted output is compared with the known label using the loss function. Backpropagation calculates gradients, and AdamW uses those gradients to update the weights. Dropout randomly disables some activations during training to reduce over-reliance on particular paths. The displayed network diagram shows representative nodes; the labels give the true layer sizes. The lab also contains the measured five-epoch weighted-loss curve and an interactive ReLU/sigmoid explorer.

We split the cohort by patient, not by individual row. That keeps a patient’s records from appearing in both training and held-out evaluation. We used 32,263 patients for training and 8,073 held-out patients, containing 311,230 hourly rows. We compared four neural-network configurations on an inner patient-grouped validation split and selected a residual MLP by validation average precision. On the untouched held-out set it achieved ROC-AUC 0.779 and average precision 0.0548. Positive-label prevalence was 0.0116, which is the average-precision no-skill reference. Its Brier score was 0.01231 versus 0.01151 for a constant-prevalence reference, so its output remains uncalibrated.

We also kept a histogram-gradient-boosting model as a classical baseline on the same split. It scored ROC-AUC 0.804 and average precision 0.0689, higher than the residual MLP. The residual MLP also did not improve on the earlier dense MLP’s average precision of 0.0601. This is an important result: using deep learning does not guarantee better performance, especially for tabular data. We report the comparison rather than hiding it. These are internal retrospective dataset results, not clinical accuracy or independent hospital validation.

I will demonstrate the application. On the Check & Chat page, I will show the ICU input form and explain that it accepts one de-identified or synthetic ICU chart row, not ring readings. After I enter at least three valid fields including a vital sign and submit, the application runs the saved PyTorch MLP and displays its raw score, observed field count, and the count of values filled by training-set medians. A score of 0.20 does not mean a 20 percent chance of disease. There is no clinically validated threshold, and a low score cannot rule out sepsis.

Then I will open the Deep Learning Lab page. I will click “Grow network” so the diagram builds from the inputs through the stem and residual blocks to the output. I will point out the separate cards for preprocessing, backpropagation, and patient-level evaluation, then show the actual five-epoch training-loss curve and move the activation comparison slider. I will finish with the measured comparison against the classical baseline. This page is intended to make the model explainable for a classroom presentation; the animation is a visual explanation, not a live display of each learned weight.

The ring interface includes eight visual themes—Gold, Onyx, Doomsday, Red, Arctic, Rose, Athena, and Batman—and an interactive assembly view. These are design concepts, not manufactured hardware. The anatomy and 3D scenes are educational illustrations. The ICU neural network does not receive ring PPG, movement, or ring temperature data. ICU charts also contain lab tests that a consumer ring cannot measure, and ICU patients differ from everyday ring users.

Our most important limitation is the gap between the model’s data and the proposed wearable. We can demonstrate deep learning on a real labeled health dataset, but we cannot conclude that the ring detects sepsis or pulmonary disease. We also cannot claim that this model detects asthma, COPD, pneumonia, bronchitis, or sleep apnea; those are not output classes of this MLP.

Future work for a genuine ring model would start with long-term ring readings from many participants, synchronized reference measurements, and clinician-confirmed outcomes for one clearly defined target. We would then compare an appropriate temporal model—such as a one-dimensional CNN or a GRU—with simpler baselines, keep all data from each participant in a single split, and test on an independent cohort. We would also need calibration, subgroup analysis, prospective evaluation, and clinical and regulatory review before considering any medical use.

To conclude, PlumoRing AI now demonstrates an actual PyTorch deep-learning model, its data preparation, forward pass, backpropagation training, patient-level evaluation, and an honest baseline comparison. The MLP scores the PhysioNet ICU sepsis early-warning label; the ring remains a concept and is not validated for disease detection. Thank you, Ma’am. We are ready for your questions.

## Live demo order

1. **Check & Chat:** introduce the dataset, show one ICU chart row, submit synthetic or de-identified values, and explain the raw MLP score and missing-field count.
2. **Deep Learning Lab:** open click “Grow network,” name the layer sizes (52 → 128-unit stem → 2 residual blocks → 1), and explain ReLU, dropout, sigmoid output, the measured loss curve, backpropagation, and AdamW. Move the activation explorer slider once.
3. **Results comparison:** point out MLP metrics alongside the classical baseline. Say that the MLP did not win this tabular-data comparison.
4. **Study Data:** explain that the ICU experiment is separate from the ring concept and other pulmonary dataset studies.
5. **Ring & Anatomy:** present the eight designs as concept models, not measured medical hardware.
6. **Conclusion:** state what evidence would be needed for a valid ring-based model.

## Likely questions and answers

### What deep-learning model did you use?
“We implemented a PyTorch residual multilayer perceptron. It has 52 inputs, a 128-unit GELU stem, two residual blocks with skip connections, and one output neuron for the PhysioNet SepsisLabel early-warning target. The 52 inputs are 26 standardized ICU fields and 26 missingness flags.”

### How is deep learning helping the present model?
“The PyTorch residual MLP is the live predictor used by Model 1. It learns nonlinear combinations of the ICU chart fields from labeled examples, instead of relying on manually written if/then rules. Its learned weights generate the SepsisLabel score shown in the demo. It makes the project a real deep-learning implementation, but it did not outperform our tree baseline on this tabular dataset, and it does not use ring readings.”

### Why use an MLP instead of a CNN, RNN, or LSTM?
“Our current input is one tabular ICU chart row, not a waveform or a sequence. An MLP fits that input type. A 1D CNN or GRU would be more suitable for ordered PPG or other time-series ring signals, but we do not have enough matched, labeled ring sequences to train and evaluate that model.”

### How does the model learn?
“The residual network runs a forward pass to produce a score. We compare that score with the known training label using weighted binary cross-entropy. Backpropagation computes gradients through the layers, and AdamW updates the weights to reduce the loss. The lab’s training trace shows weighted loss decreasing from 0.15376 to 0.12819 over five epochs.”

### What does the activation explorer show?
“The slider changes a single illustrative neuron input and computes the selected activation. ReLU returns zero for negative inputs and passes positive values through. Sigmoid maps any logit into a value between zero and one. The residual network uses GELU; the output uses sigmoid, but that output is uncalibrated and not a clinical probability.”

### Why show ReLU if the network uses GELU?
“GELU is a smooth nonlinear activation used in the residual network. It helps the network represent nonlinear combinations of chart inputs. ReLU remains in the lab as an educational comparison, not as the selected model’s hidden-layer activation.”

### Why dropout?
“Dropout temporarily disables a fraction of hidden activations during training. It is a regularization method intended to reduce overfitting. The selected residual blocks use 0.25 dropout.”

### Why AdamW and binary cross-entropy?
“The target is binary, so binary cross-entropy measures the difference between the output and the positive or negative label. AdamW updates parameters using gradients with adaptive step sizes and weight decay.”

### Why is the positive class weighted?
“Only about 1.16 percent of the held-out hourly labels are positive. A positive weight of 3 makes positive examples contribute more to the loss. This helps the learning signal for the rare class but affects score calibration, so we do not call the output a probability.”

### What are your model results?
“On the patient-held-out set, the selected residual MLP ROC-AUC is 0.779 and average precision is 0.0548, against a positive prevalence of 0.0116. Its Brier score is 0.01231, slightly worse than the constant-prevalence reference of 0.01151. The earlier dense MLP performed better with average precision 0.0601; the classical histogram-gradient-boosting baseline also performed better, with ROC-AUC 0.804 and average precision 0.0689.”

### Is 0.779 accuracy?
“No. It is ROC-AUC, a ranking metric. It does not mean 77.9 percent of cases were correctly classified. For this rare target, we also report average precision and compare it with the positive prevalence.”

### Why does the classical model perform better?
“Tree ensembles can work very well on structured tabular data, especially with nonlinear feature interactions and missing values. Deep learning is not automatically superior. The baseline comparison tells us the MLP is a valid deep-learning implementation for this experiment, but not the best-scoring candidate on this split.”

### How did you prevent data leakage?
“We assigned whole patient files to the train or test partition before model fitting. No rows from a held-out patient appear in training. Imputation medians and scaling statistics are fitted on training rows only.”

### What does the score mean?
“It is the model’s uncalibrated output for alignment with the dataset’s early-warning label. It is not a patient probability, a diagnosis, or a care threshold. The UI intentionally presents the score with that limitation.”

### What disease does it detect?
“It does not diagnose a disease. It learns the PhysioNet challenge’s SepsisLabel early-warning target from ICU chart rows. It does not identify infection source or output asthma, COPD, pneumonia, bronchitis, or sleep apnea.”

### Is this model based on ring readings?
“No. The deployed MLP accepts ICU chart data, including laboratory features. The ring designs are a separate concept. We need reliable ring readings linked to confirmed clinical outcomes before we can train or validate a ring-based disease model.”

### Why call the project PlumoRing AI if the model is ICU-based?
“The ring is the intended research application and the app communicates that concept. The current neural-network experiment is explicitly an ICU-data proxy because matched ring-and-disease data are not available. We keep the two roles separate rather than claiming that ICU data validate the ring.”

### What is the next deep-learning model you would try?
“With synchronized ring PPG and motion sequences and confirmed outcomes, I would compare a 1D CNN for local waveform patterns and a GRU for temporal context against simpler baselines. Evaluation would keep participants separate and include an untouched external cohort.”

### Is it ready for clinical use?
“No. It is a teaching and research prototype. It has no independent external validation, its output is not calibrated, and it has not been prospectively or clinically evaluated. It must not be used for medical decisions.”

## Avoid these claims

- “The ring detects sepsis.”
- “The model is 77.5% accurate.”
- “A score of 0.2 means a 20% disease chance.”
- “It detects every lung disease.”
- “The animated diagram shows the model’s actual learned weights.”

Say instead: **“We implemented a PyTorch MLP for the PhysioNet ICU SepsisLabel task. The ring is a concept, and ring-based disease detection remains future research.”**
