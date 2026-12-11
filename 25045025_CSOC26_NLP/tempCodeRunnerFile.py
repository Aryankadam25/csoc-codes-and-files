    while loss_val > 1e-4 and step < 500:
        logits = model_overfit(x_batch)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y_batch.view(-1))
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
        loss_val = loss.item()
        step += 1
        