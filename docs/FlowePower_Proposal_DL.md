# Can a neural network detect ADHD and medication state from children’s pupil responses?

Filip Hlavinka, Teodora Iliescu, Mariia Turchina

1. ### **The data**

Paper by Das, W., Khanna, 2021 using the dataset below. Short description of the paper in Architecture, Twist…..

[https\://link.springer.com/article/10.1038/s41598-021-95673-5\#Sec5](https://link.springer.com/article/10.1038/s41598-021-95673-5#Sec5)

We will have to work with .mat format so some form of preprocessing will be required. The **labels** are in “**group**”. Table array “Task\_data” contains the raw data for our analysis: Time (timestamps), **Diameter (pupil diameter)** , Position  (x,y coordinates of gaze), Events (tasks/behavioral events).	

Link to the data:

[https\://figshare.com/articles/dataset/ADHD\_Pupil\_Size\_Dataset/7218725/3?file=14298953](https://figshare.com/articles/dataset/ADHD_Pupil_Size_Dataset/7218725/3?file=14298953)

2. ### **Tasks**

**Primary task:** binary classification of ADHD vs control from pupil diameter time series.

**Secondary task:** AI API

**(maybe third task:** Children with ADHD (17) were tested both when on and off medication. We will try to classify if child is off or on medication as well.

**Maybe fourth task:** an autoencoder trained on control trials, testing whether ADHD trials show higher reconstruction error.)

**Metrics:** Balanced accuracy and ROC-AUC, cross-validation, Bootstrap confidence intervals.

3. ### **Architecture, twist, and AI API**

The original paper engineered 783 features using intuition on the pupillometric data, aggregated linear trends, fourier transform metrics, energy spectral density, approximate entropy etc. They used several classifying models (logistic regression, support vector machines etc.) and tracked several metrics including accuracy and ROC-AUC.

### *What we want to try and why*

We want to test whether **(a) learned features beat hand-engineered ones,** (b) a **general-purpose LLM can match a trained model on this task,** and (c) medication state is easier to detect than diagnosis.

To do this we will use 1D CNN (with an LSTM variant) trained, so the network learns its own features. Trial metadata such as cognitive load and distractor type can be added as extra inputs. 

Pupilometry time series → CNN feature extraction → (LSTM sequence processing) → classification head → ADHD prediction

*AI API*

Average all children trials into one trace and downsample it to about 50 numbers, or save it as a plot image.

**“**This is the average pupil response (z-scored) of a child during a task. Classify as ADHD or control. Answer with one for adhd 0 for no adhd”

Loop over all the children.

4. ### **Feasibility and timeline**

**Feasibility:** high for the main classification, since the data is public and small enough to train on a laptop or free Colab GPU. 

**Risks:**

Only 50 children, so confidence intervals will be wide.

All ADHD children were on methylphenidate, and “off” meant a 24-hour pause, which could be a confound

**Timeline :**

**Week 1:** preparing the data, preprocessing the timestamps so they match the compression in the original paper 8000ms–\>500ms, to check it matches we can compare to their graphs in supplementary information, splitting training/test, etc etc.

**Week 2:** CNN and LSTM models \- deciding the final architecture, fitting etc.

**Week 3:** LLM API comparison, error analysis, and the autoencoder if time allows. \+ report and poster

5. ###  **Learning goal**

We want to learn when deep learning is worth using on small biomedical datasets and how it compares to features based on theory. Furthermore, we will learn a neural network and an LLM compared with an interpretable baseline.

