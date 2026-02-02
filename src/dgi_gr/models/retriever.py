import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration
from .quantizer import RQVAE

class DGIModel(nn.Module):
    def __init__(self, model_name="google/flan-t5-large", codebook_sizes=[4096, 1024, 256]):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name)
        self.encoder = self.t5.encoder
        self.decoder = self.t5.decoder
        self.hidden_size = self.t5.config.d_model
        self.rq_vae = RQVAE(
            input_dim=self.hidden_size,
            codebook_sizes=codebook_sizes,
            commit_beta=0.25
        )
        self.bos_embedding = nn.Parameter(torch.randn(1, 1, self.hidden_size))

    def get_z_base(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        z_base = sum_embeddings / sum_mask
        return F.normalize(z_base, p=2, dim=-1)

    def calculate_logits(self, x, embedding_weight):
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(embedding_weight, p=2, dim=-1)
        cosine = torch.matmul(x_norm, w_norm.t())
        return cosine * 30.0

    def forward(self, target_ids, target_mask, query_ids, query_mask):
        z_base_target = self.get_z_base(target_ids, target_mask)
        soft_vectors, gt_codes, rq_loss, div_loss = self.rq_vae(z_base_target)
        z_con = sum(soft_vectors)
        z_con_norm = F.normalize(z_con, p=2, dim=-1)
        recon_loss = 1 - F.cosine_similarity(z_base_target, z_con_norm, dim=-1).mean()
        query_outputs = self.encoder(input_ids=query_ids, attention_mask=query_mask)
        z_query = self.get_z_base(query_ids, query_mask)
        temperature = 0.05
        sim_matrix = torch.matmul(z_query, z_base_target.detach().t()) / temperature
        labels = torch.arange(z_query.size(0), device=z_query.device)
        contrastive_loss = F.cross_entropy(sim_matrix, labels)
        batch_size = target_ids.size(0)
        input_vectors = torch.stack(soft_vectors[:2], dim=1)
        bos = F.normalize(self.bos_embedding, p=2, dim=-1).expand(batch_size, -1, -1)
        decoder_inputs_embeds = torch.cat([bos, input_vectors], dim=1)
        decoder_outputs = self.decoder(
            inputs_embeds=decoder_inputs_embeds,
            encoder_hidden_states=query_outputs.last_hidden_state,
            encoder_attention_mask=query_mask
        )
        sequence_output = decoder_outputs.last_hidden_state
        loss_fct = nn.CrossEntropyLoss()
        ntp_loss = 0.0
        
        for j in range(len(self.rq_vae.layers)):
            logits = self.calculate_logits(sequence_output[:, j, :], self.rq_vae.layers[j].embedding)
            ntp_loss += loss_fct(logits, gt_codes[j])
        
        return {
            "ntp_loss": ntp_loss / 3,
            "recon_loss": recon_loss,
            "rq_loss": rq_loss,
            "contrastive_loss": contrastive_loss,
            "div_loss": div_loss
        }