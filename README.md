<div align="center">
  <img src="https://github.com/user-attachments/assets/638ba60d-606b-4b5d-a549-abd411f9886e" width="300"/>
</div>



----------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MED-LLM-BR: Medical Large Language Models for Brazilian Portuguese
MED-LLM-BR is a collaborative project between [HAILab](https://github.com/HAILab-PUCPR) and [Comsentimento](https://www.comsentimento.com.br/), which aims to develop multiple medical LLMs for Portuguese language, including base models and task-specific models, with different sizes. 

## Contributions:

### Developing Resource-Efficient Clinical LLMs for Brazilian Portuguese
This project leverages LLama and Mistral as base models, adapting them through fine-tuning techniques to enhance their performance in clinical text generation tasks.

To optimize resource utilization during the fine-tuning process, we employed Low-Rank Adaptation (LoRA). This approach enables effective model adaptation with significantly reduced computational and memory requirements, making the fine-tuning process more efficient without compromising the quality of the generated clinical text.

#### Model Description
LLama: LLama is a state-of-the-art language model known for its scalability and efficiency in handling diverse natural language processing tasks. In this project, LLama serves as one of the base models for fine-tuning, aimed at adapting it to the specific requirements of clinical text generation in Portuguese.

Mistral: Mistral is another advanced language model designed to enhance performance in various text generation applications. By incorporating Mistral into the fine-tuning pipeline, MED-LLM-BR seeks to combine the strengths of multiple models to achieve superior results in generating accurate and contextually relevant clinical notes.

#### How to use the models with HuggingFace

Link model 1: [Clinical-BR-LlaMA-2-7B](https://huggingface.co/pucpr-br/Clinical-BR-LlaMA-2-7B)

Link model 2: [Clinical-BR-Mistral-7B-v0.2](https://huggingface.co/pucpr-br/Clinical-BR-Mistral-7B-v0.2)

~~~bash
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from huggingface_hub import login
login()

model_id = "pucpr-br/Clinical-BR-LlaMA-2-7B" or "pucpr-br/Clinical-BR-Mistral-7B-v0.2"
tokenizer = AutoTokenizer.from_pretrained(model_id)

model     = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
prompt = "Paciente admitido com angina instável, progredindo para infarto agudo do miocárdio (IAM) inferior no primeiro dia de internação; encaminhado para unidade de hemodinâmica, onde foi feita angioplastia com implante de stent na ponte d "	
inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
outputs = model.generate(**inputs, max_new_tokens=90)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])
~~~

#### How to use the models with ollama

Model Clinical-BR-LlaMA-2-7B:

~~~bash
$ ollama run cabelo/clinical-br-llama-2-7b
~~~

Model Clinical-BR-Mistral-7B-v0.2:

~~~bash
$ ollama run cabelo/clinical-br-mistral-7b-0.2
~~~
#### How to use the OpenVINO models with HuggingFace

[_Alessandro de Oliveira Faria_](https://github.com/cabelo) (Intel Innovator) is responsible for maintaining the quantization (fp16 and int8) of the MED-LLM-BR model for Intel OpenVINO technology, ensuring optimization and efficiency in production environments.

Link model FP16 : [Clinical-BR-LlaMA-2-7B-fp16-ov](https://huggingface.co/cabelo/Clinical-BR-LlaMA-2-7B-fp16-ov)

Link model Int8  : [Clinical-BR-LlaMA-2-7B-int8-ov](https://huggingface.co/cabelo/Clinical-BR-LlaMA-2-7B-int8-ov) 

Source and more information in [MED-LLM-BR-openvino](https://github.com/cabelo/MED-LLM-BR-openvino)

#### Citation:
```bibtex
@inproceedings{pinto2024clinicalLLMs,
  title     = {Developing Resource-Efficient Clinical LLMs for Brazilian Portuguese},
  author    = {de Souza Pinto, Jo{\~a}o Gabriel and Rodrigues de Freitas, Andrey and Martins, Anderson Carlos Gomes
               and Sawazaki, Caroline Midori Rozza and Vidal, Caroline and Silva e Oliveira, Lucas Emanuel},
  booktitle = {Intelligent Systems -- BRACIS 2024},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2024},
  pages     = {46--60},
  doi       = {10.1007/978-3-031-79038-6_4}
}
```


### Clinical continued pre-training of Qwen3.5-9B and Gemma 4 E4B
Extended version of the BRACIS 2024 work above: continued pre-training with LoRA of two newer open base models, Qwen3.5-9B-Base and Gemma 4 E4B, on Brazilian Portuguese clinical text (de-identified hospital notes, BRATECA admissions rendered as text, and SPN). The code covers corpus building and de-identification, training, and the benchmark (bits per character, end-of-note prediction, cloze, generation, memorization and canaries), with Clinical-BR-LlaMA-2-7B and Clinical-BR-Mistral-7B among the comparison models.

The adapted models are released as open weights (Apache 2.0) on Hugging Face:

Link model 1: [Clinical-BR-Qwen3.5-9B](https://huggingface.co/pucpr-br/Clinical-BR-Qwen3.5-9B)

Link model 2: [Clinical-BR-Gemma-4-E4B](https://huggingface.co/pucpr-br/Clinical-BR-Gemma-4-E4B)

Code, usage and instructions: [clinical-cpt-qwen3.5-gemma4](clinical-cpt-qwen3.5-gemma4/). The extended journal version of the paper is in preparation; until it is available, please cite the BRACIS 2024 paper above.

## License

The code in this repository is released under the [MIT License](LICENSE). The model weights on Hugging Face are released under the Apache 2.0 license (Clinical-BR-Qwen3.5-9B and Clinical-BR-Gemma-4-E4B); see each model card for the license and terms of the other models listed here.
