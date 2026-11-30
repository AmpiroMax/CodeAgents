"""Build a miniature Qwen3.5-MoE whose selected experts are known analytically."""


def write_moe(path, gguf, np):
    writer = gguf.GGUFWriter(path, "qwen35moe")
    writer.add_name("two-block router check")
    writer.add_context_length(8192)
    writer.add_block_count(2)
    writer.add_embedding_length(32)
    writer.add_head_count(1)
    writer.add_head_count_kv(1)
    writer.add_rope_dimension_count(32)
    writer.add_rope_dimension_sections([4, 6, 6, 0])
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_full_attention_interval(2)
    writer.add_ssm_conv_kernel(4)
    writer.add_ssm_inner_size(32)
    writer.add_ssm_state_size(32)
    writer.add_ssm_time_step_rank(1)
    writer.add_ssm_group_count(1)
    writer.add_feed_forward_length(32)
    writer.add_expert_feed_forward_length(16)
    writer.add_expert_shared_feed_forward_length(16)
    writer.add_expert_count(4)
    writer.add_expert_used_count(2)
    tokens = ["<unk>", "<s>", "</s>", *(f"<0x{i:02X}>" for i in range(256))]
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_token_types([2, 3, 3] + [6] * 256)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    def zeros(*shape):
        return np.zeros(shape, dtype=np.float32)

    # ChatML ends its generation prefix in LF. Emit X, then EOS. Residuals
    # pass straight through both blocks, reversing the router ordering on X.
    embeddings = zeros(len(tokens), 32)
    embeddings[:, 0] = -1
    embeddings[3 + ord("\n"), 0] = 1
    output = zeros(len(tokens), 32)
    output[3 + ord("X"), 0], output[2, 0] = 1, -1
    writer.add_tensor("token_embd.weight", embeddings)
    writer.add_tensor("output.weight", output)
    norm = np.ones(32, dtype=np.float32)
    writer.add_tensor("output_norm.weight", norm)
    for layer in range(2):
        tensors = {"attn_norm": norm, "post_attention_norm": norm}
        if layer == 0:
            tensors.update(
                attn_qkv=zeros(96, 32),
                attn_gate=zeros(32, 32),
                ssm_conv1d=zeros(96, 4),
                ssm_beta=zeros(1, 32),
                ssm_alpha=zeros(1, 32),
                ssm_norm=norm,
                ssm_out=zeros(32, 32),
            )
            writer.add_tensor("blk.0.ssm_dt.bias", zeros(1))
            writer.add_tensor("blk.0.ssm_a", -np.ones(1, dtype=np.float32))
        else:
            tensors.update(attn_q_norm=norm, attn_k_norm=norm, attn_q=zeros(64, 32))
            for name in ("attn_k", "attn_v", "attn_output"):
                tensors[name] = zeros(32, 32)
        gate = zeros(4, 32)
        gate[:, 0] = np.roll([-2, 3, 1, -1], layer)
        tensors["ffn_gate_inp"] = gate
        tensors["ffn_gate_inp_shexp"] = zeros(32)
        for name in ("gate", "up", "down"):
            shape = (32, 16) if name == "down" else (16, 32)
            tensors[f"ffn_{name}_exps"] = zeros(4, *shape)
            tensors[f"ffn_{name}_shexp"] = zeros(*shape)
            if name in ("gate", "up"):
                # The shared FFN's last channel has a measurable signal.
                # The zero down projection keeps the routing oracle intact.
                tensors[f"ffn_{name}_shexp"][-1, 0] = 0.25
        for name, data in tensors.items():
            writer.add_tensor(f"blk.{layer}.{name}.weight", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
