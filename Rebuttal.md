We thank the reviewer for taking the time to review our paper. Before addressing the specific points, we would like to clarify several potential misunderstandings.

Our paper does **not define or use the term “task kernel”**. We suspect the reviewer may have conflated our definition of $T_{MP}$ (Def. 1 )— which depends on the network's learned function — with the kernel associated with the target function (e.g. $$\Sigma_k|f_k^\ast><f_k^\ast|$$ ).
This will explain much of reviewer's questions. For this response, we assume “task kernel” refers to $T_{MP}$.

We acknowledge and cite the reviewer’s references: [1,2,5] as {49,10,36} in our manuscript. We clearly distinguish our contributions throughout:
 * [1] is discussed in Fig. 7 (“align then grow” vs. our finding on concurrent alignment and growth).
 * [2] is addressed in Fig. 2 and 4, where we highlight the limitations of distance to initial kernel and performance-based metrics in rich regimes.
 * [5] is referenced in Eq. 7 as a widely used metric for comparing kernels and operators.
 * [3] is an arXiv preprint from Jan 2025, focused on in-context learning and not directly related to rich dynamics or neural collapse.
 * [4] is commonly used PCA package.
   
Additionally, [1,2] studies NTK while our metric studies last layer kernel for computational feasibility.
 
Finally, our paper claim novelty in our **metric** as a measure of **richness, independent of performance**. We **explicitly state** that grokking as lazy-to-rich transition is a known fact (e.g. [2]), only presenting it as an example of how our metric captures findings of prior studies: 
*“Using this framework, we reveal **known** lazy-to-rich transitions without referencing performance. For example, … lazy-to-rich transition in grokking and target downscaling”.* 

### Novelty compared to prior works 
As we stated explicitly in Section 2, ”The novelty of our metric D_LR lies in using the minimum projection operator T_MP”. CKA and eigendecompositions are widely used in machine learning, but T_MP was never proposed in prior works. More importantly, prior works did not unify neural collapse (Propositions 1–2) and grokking (Fig. 4) under one measure of rich dynamics. 
In Fig.7, We explicitly discuss how the result of [1] (align then grow) differs from the observation from our method: “Interestingly, it appears to contrast with the silent alignment [49], which suggests
quality (dynamically) precedes intensity— highlighting a new direction for future research.
“In Fig. 2 and Fig. 4, we discuss how metrics used in [2], distance to the initial kernel and performance based measures, can have limits. “ Importantly, kernel deviation can be misleading in deep, rich-training regimes where most practical training occurs.” and “grokking involves a transition from a lazy, overfitting regime to a rich, generalizing one [10–13]. While prior work has analyzed the dynamics, the transition into the rich regime was often inferred from the grokking behavior of the performance. Our metric provides an independent measure that aligns and supports previous studies.” 
Finally, we are not using NTK as in [1,2], but using last layer kernels, which are more computationally feasible at practical scale.
Like all research, we have built upon prior work and have respectively cited them. Prior works did not present a metric nor compared it to other metrics (Fig. 2). The papers also performed experiments at a smaller scale than our study, never exploring the relationship on learning rate (Fig. 15), architecture (Fig. 16) or batch normalization (Fig. 6). Or the learning curve and richness.
If the reviewer finds our paper misleading or have not sufficiently explained the significance of prior work, we are more than pleased to amend the text to prevent misunderstanding.

Supervision and metric (similarity to PCA): While trajectory PCA and CKA have similarities with our method, eigenvalue decomposition is common in machine learning and science in general. Another key difference is that similarity metrics were presented as a way to measure similarity between networks, not as a measure of rich dynamics. More importantly, as we stated explicitly in Section 2, ”The novelty of our metric D_LR lies in using the minimum projection operator T_MP”. T_MP was never proposed in prior works nor was there a connection to neural collapse or grokking.  However, we will expand on literature review to clarify this potential misunderstanding.

Supervision and metric (task kernel): We wish to clarify that we never defined nor used the term “task kernel”. We will assume you are referring to T_MP, which is defined by the learned function (Definition 1) not the target function. Our metric D_LR compares T_MP  – from the output of the network – to the last layer features T – from the post-activation of the penultimate layer. Loosely speaking, for a given model (at any snapshot), we are comparing the features before (T) and after (T_MP) the last layer. Both T and T_MP do not depend on the target (true) function. 
While we explicitly stated our scope in section 2 that “we use MSE loss and supervised settings“, the metric itself is independent of the labels or the initial kernel:  “Our proposed metric evaluates the alignment between features and the learned function … without relying on class labels, accuracy, or the initial kernel”. Perhaps the reviewer confused T_MP with \sum_k |f_k^*><f_k^*|? This best fits the name “task kernel” and can explain the reviewer’s claim on the lack of novelty. 

Supervision and metric (lazy setting): The examples of lazy dynamics (e.g. large initialization) are shown in Fig.2(b,c), Fig. 4 (before grokking), and Fig. 6 (VGG16 without batchnorm). Our metric D_LR detects laziness in all cases by having a large value. Additionally, we have never assumed the model learns useful features. In fact, the main argument of the paper is to decouple the acquisition of “useful features”, as described by Bengio et al. , from rich dynamics (low-rank dynamics). This is explicitly shown in Fig.1 and Fig.3 where low-rank rich dynamics do not guarantee usefulness. 

Metrics (ii) vs. (iii): The two metrics are different. Metric (ii) determines how much of the last layer features are used by the final layer. Metric (iii) shows the intensities (thus effective rank) of the features. To be more explicit, metric (ii) depends on the learned function of the network (with the last layer), but metric (iii) depends only on the penultimate layer, and can be calculated without the last layer. The two metrics often correlate because most models are in the rich regime with small D_LR, which dictates similarity between the two. 

Toy experiments (grokking): We re-empahsize that  our paper is not claiming novelty in discovering lazy-rich transitions in grokking (e.g., in Kumar et al. 2025); Fig. 4 is the test of our metric on a known example: “Using this framework, we reveal known lazy-to-rich transitions without referencing performance. For example, … lazy-to-rich transition in grokking and target downscaling”. We are competing with other metrics proposed as the measure of rich dynamics (Fig. 2). Again, note that we are not using NTK as it is infeasible on a practical network.

Toy experiments (experiment scale): While we agree that we have not performed experiments on ImageNet dataset or LLM, we have experiments on mod-p task, MNIST, CIFAR-10, CIFAR-100 on transformers, MLP, ResNet18, and VGG16. As the reviewer also agreed, most theoretical papers and empirical papers on theory (e.g. Neural collapse) are studied on a similar or smaller scale. We have theoretically shown that our metric reproduces neural collapse as a special case and empirically shown that it agrees with prior findings on target downscaling, grokking, and label shuffling. 

The term framework: We agree with your point and will rename it as “toolkit” in the revised version.
