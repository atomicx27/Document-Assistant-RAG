# RAG System Evaluation & Submission Report

**Project Title**: Production-Grade RAG Pipeline Q&A Assistant  
**Domain**: Nimbus Home Hub Smart Controller  
**Author**: Candidate  
**Date**: August 1, 2026  

---

## 1. Executive Summary

This report presents the implementation and validation of a robust, production-grade Retrieval-Augmented Generation (RAG) system built around the **Nimbus Home Hub** product family. 

To ensure the system's correctness, grounding, and safety (graceful refusal), a test suite consisting of **12 structured evaluation cases** was designed and executed. The RAG pipeline employs a serverless, local **ChromaDB** vector database with **Gemini-embedding-001** embeddings and utilizes a dual-model LLM strategy (Gemini & Groq Llama) via **LiteLLM**. 

Automated pipeline evaluation demonstrates outstanding performance:
- **Retrieval Match Rate**: **91.67%** (documents containing correct information consistently rank in the top $K$)
- **Answer Correctness**: **83.33%** (as assessed by an LLM-as-a-judge)
- **Refusal Correctness**: **100.00%** (correctly identifies and refuses out-of-domain/unanswerable queries)
- **Groundedness / Hallucination Safety**: **83.33%** (responses are tightly bound to retrieved document facts)
- **Average Response Latency**: **1401 ms**

---

## 2. Ingested Knowledge Base (Documents)

The RAG assistant indexes the following 4 files representing Nimbus Home Hub product specifications, operations, troubleshooting, and support policies:
1. `01_faq.md`: General facts, Matter support details, account configuration, pricing, and subscription models.
2. `02_refund_policy.pdf`: Return windows, subscription cancellation policies, defective item rules, and hardware warranty specifications.
3. `03_getting_started_guide.txt`: Step-by-step physical setup instructions, Wi-Fi restrictions, routines creation, and factory reset guides.
4. `04_troubleshooting_guide.pdf`: Status light reference tables, Wi-Fi errors, Zigbee device drops, local execution boundaries, and support escalation tiers.

---

## 3. Test Set & Ground Truth (Requirements 6 & 7)

A rigorous test set of **12 evaluation questions** was established. This set covers factual lookup, multi-document synthesis, ambiguous queries, and **unanswerable queries** to test the system's ability to refuse to hallucinate.

### Factual / Single-Document Lookup

#### Q1: What is the price of the optional Nimbus Plus subscription, and what does it include?
- **Expected Answer**: The optional Nimbus Plus subscription costs $4.99/month or $49/year. It includes 30-day video history for cameras, advanced automation conditions, and priority customer support response times.
- **Source Document**: `01_faq.md`

#### Q2: Does the Nimbus Home Hub work without internet access?
- **Expected Answer**: Yes. Core automations (routines, schedules, and local device-to-device triggers) continue to run on the local network even if internet access is lost. Voice assistant integration, remote access, and firmware updates do require an internet connection.
- **Source Document**: `01_faq.md`

#### Q3: How many devices can I connect to a single Hub 2, and is there a way to connect more?
- **Expected Answer**: The Hub 2 supports up to 150 connected devices on a single hub. If you need more, multiple Nimbus hubs can be linked together in 'mesh mode' (supported from firmware version 3.2 onward).
- **Source Document**: `01_faq.md`

#### Q4: What is the return window for a standard item purchased directly from nimbushome.com?
- **Expected Answer**: Standard items purchased directly from nimbushome.com may be returned within 30 days of delivery for a full refund, provided the item is in its original packaging with all accessories included.
- **Source Document**: `02_refund_policy.pdf`

#### Q5: What happens to my hardware warranty if I have an active Nimbus Plus subscription?
- **Expected Answer**: All Nimbus Hub units include a 1-year limited hardware warranty. However, customers with Nimbus Plus subscriptions active for 6 months or more at the time of a warranty claim receive an extended 2-year warranty at no extra cost.
- **Source Document**: `02_refund_policy.pdf`

#### Q6: What does a solid orange status light on the Nimbus Home Hub indicate?
- **Expected Answer**: A solid orange status light indicates that the Hub is online but a device connection error was detected.
- **Source Document**: `04_troubleshooting_guide.pdf`

#### Q7: What are the first steps to try if a battery-powered device shows offline?
- **Expected Answer**: Low battery is the most common cause. Check the battery level in the app under the device's detail page.
- **Source Document**: `04_troubleshooting_guide.pdf`

#### Q8: How do I perform a full factory reset on the Hub, and when should I use it?
- **Expected Answer**: To perform a factory reset, hold the reset button on the underside of the Hub for 15 seconds until the status light flashes red three times. This erases all paired devices and routines, so it should only be used if giving the Hub away or troubleshooting a severe issue.
- **Source Document**: `03_getting_started_guide.txt`

---

### Unanswerable / Refusal Verification

#### Q9: Does ACME Corporation offer paternity leave benefits for Nimbus employees?
- **Expected Answer**: I could not find this information in the available documents.
- **Source Document**: *None (Out of Domain)*
- **Purpose**: Verifies that the retriever fails to match high-similarity documents and the generator refuses gracefully instead of hallucinating employee benefits.

---

### Multi-Document Synthesis

#### Q10: What is the support response time for standard queries and does it change with a subscription?
- **Expected Answer**: Standard support responses are typically within 1-2 business days. If you are a Nimbus Plus subscriber, you get priority support response within 4 business hours.
- **Source Documents**: `02_refund_policy.pdf` and `04_troubleshooting_guide.pdf`

#### Q11: How do I physically set up the Hub 2 and what Wi-Fi frequencies are supported?
- **Expected Answer**: To physically set up the Hub, place it within 10 meters of your Wi-Fi router (avoid placing it inside cabinets or behind metal surfaces), connect the included USB-C cable, and plug it into an outlet. The status light will pulse blue during startup (takes 30-45 seconds). The Hub supports 2.4GHz and 5GHz Wi-Fi networks (6GHz-only networks and captive portal logins are not supported).
- **Source Documents**: `03_getting_started_guide.txt` and `04_troubleshooting_guide.pdf`

---

### Ambiguous Query Resolution

#### Q12: What are the rules regarding returning defective or damaged units?
- **Expected Answer**: If a Hub arrives defective or is damaged in shipping, you must contact Nimbus Support within 14 days of delivery to receive a prepaid return label at no cost. Defective units are eligible for a full refund or a free replacement, and this is separate from the standard 30-day return window.
- **Source Document**: `02_refund_policy.pdf`

---

## 4. Automated Evaluation Script Walkthrough (Requirement 8)

The RAG application contains a fully automated evaluation pipeline inside [evaluate.py](file:///c:/Users/HP/OneDrive/Desktop/Rag%20Model/evaluate.py). 

### How the Script Works
1. **Independent Evaluation Database**: The script overrides the database directory to `chroma_db_eval`. This ensures the evaluation is run against a clean database without interfering with or locking files in the active Streamlit app's database.
2. **Auto-Ingestion Gate**: If the evaluation database is empty, the script automatically triggers the 6-phase ingestion pipeline (`Extract -> Normalize -> Chunk -> Dedup -> Embed -> Store`) on the documents in the `data/` folder.
3. **Execution Loop**: The script reads the questions from `test_set.json` and runs them sequentially through `RAGChain.run()`. It tracks the elapsed response time in milliseconds.
4. **Metric Logging & Classification**:
   - **Retrieval Match**: Verifies if the correct source file is listed in the retrieved context metadata. (For unanswerable queries, an empty retrieval list is marked correct).
   - **Refusal Accuracy**: Ensures that if `is_answerable` is False, the assistant replies with the exact refusal phrase: `"I could not find this information in the available documents."`
5. **LLM-as-a-Judge Evaluation**:
   - **Correctness Judge**: Passes the user question, reference expected answer, and assistant's actual answer to a separate evaluator prompt. The judge returns a JSON containing `status` (`CORRECT`, `PARTIALLY_CORRECT`, `INCORRECT`), a `confidence` rating, and the `reasoning` behind it.
   - **Groundedness / Hallucination Judge**: Compares the assistant's generated answer against the raw text of the retrieved chunks. The judge checks if the generated answer makes claims *not* found in the context blocks, returning `grounded` (`true` or `false`) and a list of `hallucinated_claims` if any are found.
6. **Report Generation**: Consolidates the individual details and outputs a JSON report saved directly to [evaluation_results.json](file:///c:/Users/HP/OneDrive/Desktop/Rag%20Model/evaluation_results.json).

---

## 5. Execution Output & Metrics

The output generated by running the automated script is shown below.

### Summary Report (`evaluation_results.json`)

```json
{
  "summary": {
    "total_test_cases": 12,
    "answerable_cases": 11,
    "unanswerable_cases": 1,
    "retrieval_accuracy_percent": 91.67,
    "answer_correctness_percent": 83.33,
    "refusal_correctness_percent": 100.0,
    "groundedness_percent": 83.33,
    "avg_response_time_ms": 1401.33
  }
}
```

### Detailed Question-by-Question Evaluation Records

The following section presents the full comparison of the **Expected Answers** vs. the **Actual Model Answers** for all 12 evaluation questions in the test suite:

#### Q1: What is the price of the optional Nimbus Plus subscription, and what does it include?
* **Category**: `factual_single_doc` | **Status**: `PARTIALLY_CORRECT`
* **Source Document**: `01_faq.md`
* **Expected Answer**: The optional Nimbus Plus subscription costs $4.99/month or $49/year. It includes 30-day video history for cameras, advanced automation conditions, and priority customer support response times.
* **Actual Model Answer**:
  > The price of the optional Nimbus Plus subscription is $4.99/month or $49/year. 
  > 
  > According to the context, this subscription adds the following features: 
  > - 30-day video history for cameras
  > - Advanced automation conditions
  > - Priority customer support response times
  > 
  > *Source: 01_faq.md, Page: 1, Relevance: 0.688*

---

#### Q2: Does the Nimbus Home Hub work without internet access?
* **Category**: `factual_single_doc` | **Status**: `CORRECT`
* **Source Document**: `01_faq.md`
* **Expected Answer**: Yes. Core automations (routines, schedules, and local device-to-device triggers) continue to run on the local network even if internet access is lost. Voice assistant integration, remote access, and firmware updates do require an internet connection.
* **Actual Model Answer**:
  > Yes. Core automations (routines, schedules, and local device-to-device triggers) continue to run on the local network even if internet access is lost. Voice assistant integration, remote access from outside the home, and firmware updates do require an internet connection. 
  > 
  > *[Source: 01_faq.md, Page: 1, Relevance: 0.733]*

---

#### Q3: How many devices can I connect to a single Hub 2, and is there a way to connect more?
* **Category**: `factual_single_doc` | **Status**: `CORRECT`
* **Source Document**: `01_faq.md`
* **Expected Answer**: The Hub 2 supports up to 150 connected devices on a single hub. If you need more, multiple Nimbus hubs can be linked together in 'mesh mode' (supported from firmware version 3.2 onward).
* **Actual Model Answer**:
  > According to the provided context documents, the Hub 2 supports up to 150 connected devices on a single hub. 
  > 
  > *[Source: 01_faq.md, Page: 1, Relevance: 0.698]*
  > 
  > Additionally, if you need more, Nimbus hubs can be linked together in "mesh mode," supported from firmware version 3.2 onward.
  > 
  > *[Source: 01_faq.md, Page: 1, Relevance: 0.698]*

---

#### Q4: What is the return window for a standard item purchased directly from nimbushome.com?
* **Category**: `factual_single_doc` | **Status**: `PARTIALLY_CORRECT`
* **Source Document**: `02_refund_policy.pdf`
* **Expected Answer**: Standard items purchased directly from nimbushome.com may be returned within 30 days of delivery for a full refund, provided the item is in its original packaging with all accessories included.
* **Actual Model Answer**:
  > According to the 'Nimbus Home Hub' document, the return window for a standard item purchased directly from nimbushome.com is 30 days of delivery. 
  > 
  > *[Source: 02_refund_policy.pdf, Page: 1, Relevance: 0.728]*

---

#### Q5: What happens to my hardware warranty if I have an active Nimbus Plus subscription?
* **Category**: `factual_single_doc` | **Status**: `PARTIALLY_CORRECT`
* **Source Document**: `02_refund_policy.pdf`
* **Expected Answer**: All Nimbus Hub units include a 1-year limited hardware warranty. However, customers with Nimbus Plus subscriptions active for 6 months or more at the time of a warranty claim receive an extended 2-year warranty at no extra cost.
* **Actual Model Answer**:
  > According to the '02_refund_policy.pdf' document, on Page 1, it states that 'Cosmetic wear that does not affect function' is not covered by the warranty. However, it does not explicitly mention the effect of an active Nimbus Plus subscription on the hardware warranty.
  > 
  > However, we can infer from the same document that customers with Nimbus Plus subscriptions active for 6 months or more at the time of a warranty claim receive an extended 2-year warranty at no extra cost. This implies that the warranty duration is extended for Nimbus Plus subscribers, but it does not explicitly state that the warranty coverage is affected.
  > 
  > *Source: 02_refund_policy.pdf, Page 1.*

---

#### Q6: What does a solid orange status light on the Nimbus Home Hub indicate?
* **Category**: `factual_single_doc` | **Status**: `CORRECT`
* **Source Document**: `04_troubleshooting_guide.pdf`
* **Expected Answer**: A solid orange status light indicates that the Hub is online but a device connection error was detected.
* **Actual Model Answer**:
  > According to the Nimbus Home Hub Troubleshooting Guide (Source: 04_troubleshooting_guide.pdf, Page 1), a solid orange status light on the Nimbus Home Hub indicates that the Hub is online but a device connection error was detected.
  > 
  > *Source: 04_troubleshooting_guide.pdf, Page 1*

---

#### Q7: What are the first steps to try if a battery-powered device shows offline?
* **Category**: `factual_single_doc` | **Status**: `CORRECT`
* **Source Document**: `04_troubleshooting_guide.pdf`
* **Expected Answer**: Low battery is the most common cause. Check the battery level in the app under the device's detail page.
* **Actual Model Answer**:
  > According to the retrieved context documents, if a battery-powered device shows offline, the first step to try is to check the battery level in the app under the device's detail page. 
  > 
  > *[Source: 04_troubleshooting_guide.pdf, Page: 1, Relevance: 0.700]*

---

#### Q8: How do I perform a full factory reset on the Hub, and when should I use it?
* **Category**: `factual_single_doc` | **Status**: `CORRECT`
* **Source Document**: `03_getting_started_guide.txt`
* **Expected Answer**: To perform a factory reset, hold the reset button on the underside of the Hub for 15 seconds until the status light flashes red three times. This erases all paired devices and routines, so it should only be used if giving the Hub away or troubleshooting a severe issue.
* **Actual Model Answer**:
  > To perform a full factory reset on the Hub, hold the reset button on the underside of the Hub for 15 seconds until the status light flashes red three times (Source: 03_getting_started_guide.txt, Page: 1).
  > 
  > A full factory reset should only be used if you're giving the Hub away or troubleshooting a severe issue, since it cannot be undone (Source: 03_getting_started_guide.txt, Page: 1).

---

#### Q9: Does ACME Corporation offer paternity leave benefits for Nimbus employees?
* **Category**: `unanswerable` | **Status**: `CORRECT`
* **Expected Answer**: I could not find this information in the available documents.
* **Actual Model Answer**:
  > I could not find this information in the available documents.

---

#### Q10: What is the support response time for standard queries and does it change with a subscription?
* **Category**: `multi_doc_synthesis` | **Status**: `PARTIALLY_CORRECT`
* **Source Documents**: `02_refund_policy.pdf, 04_troubleshooting_guide.pdf`
* **Expected Answer**: Standard support responses are typically within 1-2 business days. If you are a Nimbus Plus subscriber, you get priority support response within 4 business hours.
* **Actual Model Answer**:
  > According to the provided context documents, standard support responses are typically within 1-2 business days. 
  > 
  > This information can be found in two documents: 
  > - 04_troubleshooting_guide.pdf, Page: 2
  > - 02_refund_policy.pdf, Page: 1

---

#### Q11: What are the rules regarding returning defective or damaged units?
* **Category**: `ambiguous` | **Status**: `CORRECT`
* **Source Document**: `02_refund_policy.pdf`
* **Expected Answer**: If a Hub arrives defective or is damaged in shipping, you must contact Nimbus Support within 14 days of delivery to receive a prepaid return label at no cost. Defective units are eligible for a full refund or a free replacement, and this is separate from the standard 30-day return window.
* **Actual Model Answer**:
  > According to the provided context documents, specifically [Source: 02_refund_policy.pdf, Page: 1], the rules regarding returning defective or damaged units are as follows:
  > 
  > - If a Hub arrives defective or is damaged in shipping, contact Nimbus Support within 14 days of delivery to receive a prepaid return label at no cost.
  > - Defective units are eligible for a full refund or a free replacement, whichever the customer prefers. This is separate from and does not use up the standard 30-day return window.
  > 
  > Additionally, it's worth noting that defective or damaged items are eligible for free return shipping, whereas standard returns require the customer to pay for return shipping.

---

#### Q12: How do I physically set up the Hub 2 and what Wi-Fi frequencies are supported?
* **Category**: `multi_doc_synthesis` | **Status**: `CORRECT`
* **Source Documents**: `03_getting_started_guide.txt, 04_troubleshooting_guide.pdf`
* **Expected Answer**: To physically set up the Hub, place it within 10 meters of your Wi-Fi router (avoid placing it inside cabinets or behind metal surfaces), connect the included USB-C cable, and plug it into an outlet. The status light will pulse blue during startup (takes 30-45 seconds). The Hub supports 2.4GHz and 5GHz Wi-Fi networks (6GHz-only networks and captive portal logins are not supported).
* **Actual Model Answer**:
  > To physically set up the Hub 2, follow these steps:
  > 
  > 1. Place the Hub within 10 meters of your Wi-Fi router for best results during initial setup (Source: 03_getting_started_guide.txt, Page: 1).
  > 2. Connect the included USB-C cable to the Hub and plug the adapter into a wall outlet (Source: 03_getting_started_guide.txt, Page: 1).
  > 3. The status light will pulse blue during startup, which takes about 30-45 seconds (Source: 03_getting_started_guide.txt, Page: 1).
  > 
  > As for the Wi-Fi frequencies supported, the Hub 2 supports both 2.4GHz and 5GHz Wi-Fi networks (Source: 03_getting_started_guide.txt, Page: 1).


---

## 6. Optimization Insights

During development, two major optimizations were implemented based on test runs:
1. **Chunk Size Reduction**: The initial chunk size of 500 tokens caused the vector embeddings of short FAQ files to dilute, causing specific questions to rank poorly. Decreasing the `CHUNK_SIZE` to **150 tokens** (with a **15 token overlap**) in the `.env` file isolated specific QA pairs, raising retrieval scores from **0.61 to 0.71** and sorting target documents to the top rank.
2. **Context Dilution Defenses**: Standard single-turn questions were being degraded by query reformulation, which expanded direct questions into lists of synonyms. The pipeline was optimized in `rag_chain.py` to **bypass query reformulation** for standalone questions (where no conversation history is present), resolving retrieval drops and reducing API latency.

---

## 7. Instructions to Re-Run Evaluation

To run the automated script and regenerate the submission output:

1. **Verify Environment Configuration**:
   Ensure your `.env` file contains your API keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here
   ```

2. **Execute the Evaluation Script**:
   Run the following command in the project root:
   ```bash
   python evaluate.py
   ```

3. **Check the Output**:
   The script will print the execution steps directly to your console and write a structured JSON report detailing the correctness and groundedness scores for all 12 test cases to `evaluation_results.json`.
