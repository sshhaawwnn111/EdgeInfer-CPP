[ 輸入 Hidden State x ]  (形狀: [1, 896]，同時備份一份當作 residual_1)
          │
          ▼
  ┌───────────────────────────────────────────────────────────┐
  │ 【前半段：Self-Attention 模組】 (你 Day 12 寫的 AttentionLayer) │
  │  1. Input RMSNorm        ──► transformer_ops.cu (Day 13)  │
  │  2. Q / K / V Linear     ──► linear.cu (Day 11)           │
  │  3. Q / K / V Bias Add   ──► transformer_ops.cu (Day 13)  │
  │  4. RoPE 位置旋轉        ──► rope.cu                      │
  │  5. 寫入 KV Cache        ──► kv_cache.cu                  │
  │  6. GQA Attention 計算   ──► gqa_attention.cu             │
  │  7. Output Linear (O)    ──► linear.cu (Day 11)           │
  └───────────────────────────────────────────────────────────┘
          │
          ▼
  8. Residual Add (殘差相加) ──► transformer_ops.cu (把第7步輸出 + 最開頭的 residual_1)
          │                      (相加後的結果同時備份一份當作 residual_2)
          ▼
  ┌───────────────────────────────────────────────────────────┐
  │ 【後半段：SwiGLU MLP 模組】 (今天準備補齊的部分)             │
  │  9. Post-Attn RMSNorm    ──► transformer_ops.cu (Day 13)  │
  │ 10. Gate & Up Linear     ──► linear.cu (呼叫兩次, 896->4864)│
  │ 11. SiLU × Up 門控相乘   ──► transformer_ops.cu (Day 13)  │
  │ 12. Down Linear          ──► linear.cu (4864->896)        │
  └───────────────────────────────────────────────────────────┘
          │
          ▼
  13. Residual Add (殘差相加) ──► transformer_ops.cu (把第12步輸出 + 第8步備份的 residual_2)
          │
          ▼
  [ 這一層的最終輸出 Hidden State ]  (形狀回到 [1, 896]，送進下一層當輸入！)