# 10-Minute Academic Presentation Script

**Project:** A Joint NLU System for Maritime Communication  
**Format:** English presentation script based on the current LaTeX PPT  
**Recommended duration:** about 10 minutes

---

## Slide 1. Title Page

Good morning everyone. I am ZhenYu.  

Today I will present my project on a joint NLU system for Chinese-English mixed maritime communication.

---

## Slide 2. Outline

This presentation covers the background, objectives, methodology, results, discussion, future work, and conclusion.

I will mainly focus on the methodology, experimental results, and discussion.

---

## Slide 3. Introduction

Maritime communication is safety-critical and should follow **Standardised Maritime Communication Phrases**, or **SMCP**.

However, real commands are often Chinese-English mixed and not fully standardised. This creates ambiguity and makes manual interpretation difficult.

This motivates the use of **Natural Language Understanding**, or **NLU**, for automatic command interpretation.

---

## Slide 4. Project Objectives and Scope

This project has three objectives:

First, build a joint NLU model for **intent classification** and **named entity recognition**.  
Second, compare a Chinese RoBERTa model with a multilingual XLM-RoBERTa model.  
Third, build a demonstration system for end-to-end command understanding.

The dataset contains **1,064 annotated sentences**, with **14 intent classes** and **4 entity types** under **BIO tagging**.

---

## Slide 5. Methodology Overview

Now I will move to the methodology.

The overall workflow contains four major stages.

First, I prepare and organise the annotated maritime dataset.  
Second, I perform **sub-word tokenisation and dynamic BIO label alignment**.  
Third, I train a **joint model with a shared encoder and dual task heads**.  
Finally, I evaluate the models and integrate the best one into an interactive demo.

This workflow is designed so that the same system can support both **research comparison** and **practical demonstration**.

---

## Slide 6. Data Processing and Dynamic Label Alignment

This slide explains one of the most important preprocessing steps in the project.

The raw dataset is stored at the **character level**, which means each row corresponds to one character together with its BIO label and sentence identifier. These rows are grouped into complete sentence samples, and each sample contains three parts: the sentence text, an intent label, and a full BIO sequence.

The challenge appears after tokenisation. Modern Transformer encoders use **sub-word tokenisers**, so the number of tokens is often different from the number of original characters. This creates a mismatch between the original BIO labels and the token sequence.

To solve this problem, I use **offset mapping**. The basic idea is to map each token back to its starting character position, and then assign the corresponding BIO label from the original sentence. Special tokens are ignored by assigning them the value **-100**, so they do not contribute to the loss.

This alignment step is necessary because without it, token-level NER training would be inconsistent and the evaluation would become unreliable.

---

## Slide 7. Core Joint NLU Architecture

This slide shows the core model architecture.

The design is based on a **shared encoder with two task-specific heads**, so it is a typical **joint learning framework**.

The encoder first transforms the entire maritime command into contextual representations. On top of this shared representation, the model branches into two heads.

The first branch is the **intent head**. It uses the sentence-level representation to predict the overall command type, such as navigation, reporting, anchoring, or maintaining distance.

The second branch is the **named entity recognition head**. It uses token-level representations to predict BIO tags for four entity categories: **vessel**, **location**, **area type**, and **action modifier**.

The reason for using this dual-head structure is that maritime commands contain both **global semantics** and **local entity information**. Intent classification needs a sentence-level understanding of the command, while NER needs fine-grained token-level decisions. A joint model allows both tasks to share useful contextual information.

---

## Slide 8. Demo System Architecture

Besides the model itself, I also implemented a lightweight demo system.

The input can be either speech or text. The backend first performs **Automatic Speech Recognition**, or **ASR**, if the input is audio. Then the recognised text is passed into the NLU model. The predicted intent and entities are further converted into structured actions and standardised maritime expressions, and the result is visualised in a web interface.

This demo is important because it shows that the project is not only an offline modelling exercise, but also has practical value for real-time maritime command assistance.

---

## Slide 9. Experimental Results: Main Comparison

Now I will move to the experimental results.

This is the main comparison between the two model versions.

Version 1 uses **Chinese RoBERTa-wwm**, while Version 2 uses **XLM-RoBERTa Base**.

The most important finding is that **Version 2 clearly outperforms Version 1 in intent classification**. Its intent accuracy reaches **80.75%**, compared with **71.36%** for Version 1. The macro-F1 score also improves substantially.

For NER, the improvement is much smaller. The entity-level F1 rises only from about **0.465** to **0.478**. So the main gain of Version 2 lies in **better command-level understanding**, not in a dramatic breakthrough in entity extraction.

This result suggests that the multilingual backbone is particularly helpful for **Chinese-English mixed commands**, where code-switching is common.

---

## Slide 10. Experimental Results: Detailed Analysis

This page gives a more detailed interpretation.

On the left is the **confusion matrix** for Version 2. It shows that some intent classes are recognised quite well, but others are still confused with neighbouring categories. This is common in maritime instructions because some command types share similar wording patterns.

On the right is the detailed comparison of **NER precision, recall, and F1**. We can see that recall is consistently higher than precision. This means the model is often able to detect potential entity regions, but it still makes too many **false positive** predictions or boundary errors.

So even though Version 2 is the best overall model, NER remains the main bottleneck.

---

## Slide 11. Experimental Results: Summary Comparison

This page summarises the comparison from three perspectives.

The radar chart shows that Version 2 dominates Version 1 on most of the key performance dimensions, especially on intent-related metrics.

The parameter efficiency figure also highlights an important trade-off. Version 2 is significantly larger than Version 1, but the performance gain, especially in intent classification, is strong enough to justify the additional complexity in this project setting.

So from the overall perspective, Version 2 is selected as the final model.

---

## Slide 12. Discussion: Model Comparison and Structured Output

In the discussion section, I first explain what the comparison means at a practical level.

The main conclusion is that **multilingual pre-training matters**. Maritime communication in my dataset is not purely Chinese or purely English. It contains code-switching, mixed terminology, and domain-specific phrasing. Because of this, XLM-RoBERTa is better able to model the command semantics than the Chinese-only RoBERTa baseline.

The examples on the right also show the practical goal of the system. The purpose is not only to classify a command, but to transform a relatively natural maritime instruction into a more structured machine-readable command representation.

This matters because autonomous systems or decision-support systems need commands in a more explicit format, not only in raw natural language.

---

## Slide 13. Discussion: NER Performance Analysis

This slide explains why NER remains difficult.

There are three main reasons.

First, there is a **severe class imbalance** problem in BIO tagging. Most tokens belong to the **O** class, while actual entity tokens are relatively sparse. As a result, the NER loss is dominated by non-entity tokens, which makes the model less sensitive to entity boundaries.

Second, there is still **sub-word tokenisation misalignment**. Even though offset mapping solves the basic alignment issue, boundary labels can still become less stable when one original span corresponds to multiple sub-word pieces.

Third, there is a clear **precision-recall gap**. Both models achieve higher recall than precision, which means they often identify entity-like spans but do not mark the exact boundaries correctly. This is why the overall NER F1 remains relatively low.

So the discussion section shows that the core weakness of the current system is no longer intent understanding, but **fine-grained entity extraction**.

---

## Slide 14. Future Work

Based on these findings, there are several possible future improvements.

One direction is to add a **Conditional Random Field decoding layer** to enforce more valid BIO transitions. Another direction is to use **focal loss** or **class-balanced loss** to reduce the dominance of the O label.

In addition, expanding the annotated maritime dataset would likely improve generalisation, especially for low-frequency entity types. Finally, a lightweight deployment model could make the system more suitable for practical onboard applications.

---

## Slide 15. Conclusion

To conclude, this project developed a joint maritime NLU system for Chinese-English mixed commands and compared two encoder backbones.

The final result shows that **Version 2, based on XLM-RoBERTa, is the best model**. It significantly improves intent classification and slightly improves NER compared with the Chinese RoBERTa baseline.

The project also demonstrates that multilingual pre-training is beneficial for code-switching maritime communication, while named entity recognition remains the key technical challenge for future improvement.

In addition, the implementation of a working demo system shows the practical feasibility of this research direction.

---

## Slide 16. Q\&A

Thank you very much for listening.  
I am happy to take any questions.

---

## Short Delivery Notes

- Total length should be around **9 to 10 minutes** at normal speaking speed.
- Recommended emphasis:
  - Introduction + Objectives: about **1.5 minutes**
  - Methodology: about **3.5 minutes**
  - Experimental Results: about **2.5 minutes**
  - Discussion: about **1.5 minutes**
  - Future Work + Conclusion: about **1 minute**
- When presenting, do not read every bullet on the slides. Use the slides as visual support and focus your spoken explanation on:
  - why the task is important,
  - how the joint model works,
  - why Version 2 is better,
  - and why NER is still challenging.
