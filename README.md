Model Evaluation

The fine-tuned T5 model was evaluated against the original t5-base model using ROUGE and BERTScore metrics.

Evaluation Results
Metric	Fine-tuned T5	T5-base	Improvement
ROUGE-1	0.4973	0.2715	+0.2258
ROUGE-2	0.2620	0.0939	+0.1681
ROUGE-L	0.4170	0.2132	+0.2037
BERTScore Precision	0.9195	0.8438	+0.0757
BERTScore Recall	0.9158	0.8813	+0.0345
BERTScore F1	0.9175	0.8618	+0.0557
Average Summary Length (words)	15.76	25.18	—
Reference Summary Length (words)	18.62	—	—
Key Findings
The fine-tuned T5 model significantly outperformed the original t5-base model across all ROUGE metrics.
ROUGE-1: Improved from 0.2715 to 0.4973.
ROUGE-2: Improved from 0.0939 to 0.2620.
ROUGE-L: Improved from 0.2132 to 0.4170.
BERTScore F1: Improved from 0.8618 to 0.9175.
The fine-tuned model generated more concise summaries, averaging 15.76 words, compared with 25.18 words for the base model.
Conclusion

The evaluation results demonstrate that fine-tuning the T5 model improved summary quality, semantic similarity, and conciseness compared with the original t5-base model.
