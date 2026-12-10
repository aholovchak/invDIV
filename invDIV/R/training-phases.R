################################################################################
# Training phases for invDIV
#
# Assumes nnmodel.R already defines:
#   - model_g()
#   - model_h()
#   - model_f()
#
# Smart behavior:
#   - n <= full_batch_n: full-batch training
#   - n >  full_batch_n: stochastic mini-batch training
################################################################################


################################################################################
# Helper: batch mode label
################################################################################

get_batch_mode <- function(batches, n) {
  if (length(batches) == 1 && length(batches[[1]]) == n) {
    "full-batch"
  } else {
    "stochastic mini-batch"
  }
}


################################################################################
# Helper: create mini-batches
################################################################################

make_batches <- function(n,
                         batch_size = NULL,
                         shuffle = TRUE,
                         drop_last = TRUE,
                         batches_per_epoch = NULL,
                         full_batch_n = 10000) {
  
  # --------------------------------------------------------------------------
  # Automatic full-batch mode for small / medium data
  # --------------------------------------------------------------------------
  if (!is.null(full_batch_n) && n <= full_batch_n) {
    return(list(seq_len(n)))
  }
  
  # --------------------------------------------------------------------------
  # Full-batch fallback
  # --------------------------------------------------------------------------
  if (is.null(batch_size) || batch_size >= n) {
    return(list(seq_len(n)))
  }
  
  # --------------------------------------------------------------------------
  # Stochastic mini-batch mode:
  # each epoch uses batches_per_epoch random mini-batches.
  # --------------------------------------------------------------------------
  if (!is.null(batches_per_epoch)) {
    batches <- lapply(seq_len(batches_per_epoch), function(i) {
      sample.int(n, size = batch_size, replace = FALSE)
    })
    
    return(batches)
  }
  
  # --------------------------------------------------------------------------
  # Full-pass mini-batch mode:
  # each epoch loops once over the full dataset.
  # --------------------------------------------------------------------------
  idx_all <- if (shuffle) sample.int(n) else seq_len(n)
  
  starts <- seq.int(1, n, by = batch_size)
  
  batches <- lapply(starts, function(s) {
    e <- min(s + batch_size - 1, n)
    idx_all[s:e]
  })
  
  if (drop_last) {
    batches <- batches[lengths(batches) == batch_size]
  } else {
    batches <- batches[lengths(batches) >= 2]
  }
  
  batches
}


################################################################################
# train_gen_g
################################################################################

train_gen_g <- function(Z, X,
                        epsx_dim = 50,
                        z_emb_dim = 32,
                        z_encoder_type = "none",
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        num_layer = 3,
                        num_epochs = 1000,
                        batch_size = 512,
                        batches_per_epoch = 1,
                        drop_last = TRUE,
                        full_batch_n = 10000,
                        lr = 1e-3,
                        beta = 1,
                        silent = FALSE,
                        device = device) {
  
  n <- nrow(X)
  
  z_dim <- ncol(Z)
  out_dim_g <- ncol(X)
  
  # --------------------------------------------------------------------------
  # Initialize generator g: g(Z, eps_X) -> X_hat
  # --------------------------------------------------------------------------
  gen_g <- model_g(
    z_dim = z_dim,
    epsx_dim = epsx_dim,
    z_emb_dim = z_emb_dim,
    z_encoder_type = z_encoder_type,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_g,
    num_layer = num_layer
  )
  
  gen_g$to(device = device)
  gen_g$train()
  
  optim_gen_g <- optim_adam(gen_g$parameters, lr = lr)
  
  Z <- torch_tensor(Z, dtype = torch_float(), device = device)
  X <- torch_tensor(X, dtype = torch_float(), device = device)
  
  loss_vec_g <- matrix(nrow = num_epochs, ncol = 3)
  colnames(loss_vec_g) <- c(
    "Energy loss",
    "E(||U-Uhat||)",
    "E(||Uhat-Uhat'||)"
  )
  
  print_at <- pmax(1, floor(seq(1, num_epochs, length = 11)))
  
  for (epoch in seq_len(num_epochs)) {
    
    batches <- make_batches(
      n = n,
      batch_size = batch_size,
      shuffle = TRUE,
      drop_last = drop_last,
      batches_per_epoch = batches_per_epoch,
      full_batch_n = full_batch_n
    )
    
    epoch_loss_sum <- c(0, 0, 0)
    epoch_weight_sum <- 0
    
    for (idx in batches) {
      
      b <- length(idx)
      
      Z_b <- Z[idx, ]
      X_b <- X[idx, ]
      
      optim_gen_g$zero_grad()
      
      eps_x1 <- torch_randn(b, epsx_dim, device = device)
      eps_x2 <- torch_randn(b, epsx_dim, device = device)
      
      gen_X1 <- gen_g(Z_b, eps_x1)
      gen_X2 <- gen_g(Z_b, eps_x2)
      
      if (beta == 1) {
        loss_fct <- energyloss(
          x0 = X_b,
          x = gen_X1,
          xp = gen_X2,
          verbose = TRUE
        )
      } else {
        loss_fct <- energylossbeta(
          x0 = X_b,
          x = gen_X1,
          xp = gen_X2,
          beta = beta,
          verbose = TRUE
        )
      }
      
      batch_loss <- sapply(loss_fct, as.numeric)
      
      epoch_loss_sum <- epoch_loss_sum + b * batch_loss
      epoch_weight_sum <- epoch_weight_sum + b
      
      loss_fct[[1]]$backward()
      optim_gen_g$step()
    }
    
    loss_vec_g[epoch, ] <- signif(epoch_loss_sum / epoch_weight_sum, 3)
    
    if (!silent && epoch %in% print_at) {
      if (epoch == 1) {
        train_mode <- get_batch_mode(batches, n)
        cat("Training generator g (Step I, ", train_mode, ")\n", sep = "")
      }
      
      cat(
        "\r",
        round(100 * epoch / num_epochs),
        "% complete, epoch:",
        epoch,
        "| batches:",
        length(batches),
        "\n"
      )
      
      print(loss_vec_g[epoch, ])
    }
  }
  
  # Freeze model
  for (param in gen_g$parameters) {
    param$requires_grad_(FALSE)
  }
  
  gen_g$eval()
  
  # Metadata
  gen_g$z_dim <- z_dim
  gen_g$z_emb_dim <- z_emb_dim
  gen_g$z_encoder_type <- z_encoder_type
  gen_g$warn_dim_threshold <- warn_dim_threshold
  gen_g$out_dim <- out_dim_g
  gen_g$noise_dim <- epsx_dim
  
  return(list(
    gen_g = gen_g,
    loss_vec_g = loss_vec_g
  ))
}


################################################################################
# train_gen_hf
################################################################################

train_gen_hf <- function(Z, X, Y, epsH, gen_g,
                         epsh_dim = 50,
                         epsy_dim = 50,
                         h_dim = NULL,
                         z_emb_dim_h = 32,
                         x_emb_dim_h = 128,
                         x_emb_dim_f = 128,
                         x_encoder_type_h = "none",
                         z_encoder_type_h = "none",
                         x_encoder_type_f = "none",
                         warn_dim_threshold = 3,
                         hidden_dim = 100,
                         alpha = 0.01,
                         num_layer = 3,
                         num_epochs = 1000,
                         batch_size = 512,
                         batches_per_epoch = 1,
                         drop_last = TRUE,
                         full_batch_n = 10000,
                         lr = 1e-3,
                         beta = 1,
                         lambda_mse = 1e-4,
                         generator = "post_additive",
                         h_noise_anneal = 0.5,
                         silent = FALSE,
                         device = device) {
  
  n <- nrow(X)
  generator <- match.arg(generator, c("post_additive", "unrestricted"))
  
  if (is.null(h_dim)) {
    h_dim <- ncol(X)
  }
  
  if (is.null(dim(Y))) {
    Y <- matrix(Y, ncol = 1)
  }
  
  x_dim <- ncol(X)
  z_dim <- ncol(Z)
  
  out_dim_h <- h_dim
  out_dim_f <- ncol(Y)
  
  # --------------------------------------------------------------------------
  # Initialize h: h(X, Z, eps_H) -> H_hat
  # --------------------------------------------------------------------------
  gen_h <- model_h(
    x_dim = x_dim,
    z_dim = z_dim,
    epsh_dim = epsh_dim,
    x_emb_dim = x_emb_dim_h,
    z_emb_dim = z_emb_dim_h,
    x_encoder_type = x_encoder_type_h,
    z_encoder_type = z_encoder_type_h,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_h,
    num_layer = num_layer
  )
  
  # --------------------------------------------------------------------------
  # Initialize f: f(X_raw, H_hat, eps_Y) -> Y_hat
  #   post_additive: f(x, h, eps_Y) = f1(x) + f2(h, eps_Y)  (Assumption M1)
  #   unrestricted:  f(x, h, eps_Y) one network of all inputs
  # --------------------------------------------------------------------------
  model_f_class <- if (generator == "post_additive") model_f_pa else model_f
  gen_f <- model_f_class(
    x_dim = x_dim,
    h_dim = h_dim,
    epsy_dim = epsy_dim,
    x_emb_dim = x_emb_dim_f,
    x_encoder_type = x_encoder_type_f,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_f,
    num_layer = num_layer
  )
  
  gen_h$to(device = device)
  gen_f$to(device = device)
  
  gen_h$train()
  gen_f$train()
  
  # Freeze gen_g
  for (param in gen_g$parameters) {
    param$requires_grad_(FALSE)
  }
  
  gen_g$eval()
  
  params_hf <- c(gen_h$parameters, gen_f$parameters)
  optim_gen_hf <- optim_adam(params_hf, lr = lr)
  
  Z <- torch_tensor(Z, dtype = torch_float(), device = device)
  X <- torch_tensor(X, dtype = torch_float(), device = device)
  Y <- torch_tensor(Y, dtype = torch_float(), device = device)
  
  loss_vec_hf <- matrix(nrow = num_epochs, ncol = 3)
  loss_vec_h <- matrix(nrow = num_epochs, ncol = 3)
  loss_vec_f <- matrix(nrow = num_epochs, ncol = 3)
  
  colnames(loss_vec_hf) <- colnames(loss_vec_h) <- colnames(loss_vec_f) <- c(
    "Energy loss",
    "E(||U-Uhat||)",
    "E(||Uhat-Uhat'||)"
  )
  
  print_at <- pmax(1, floor(seq(1, num_epochs, length = 11)))
  
  for (epoch in seq_len(num_epochs)) {
    
    # Annealing of the representation noise: the scale s_t of eps_H decreases
    # linearly from 1 to 0 at epoch h_noise_anneal * num_epochs and is 0
    # afterwards, so the fitted h is deterministic. NULL: no annealing.
    if (!is.null(h_noise_anneal)) {
      gen_h$noise_scale <- max(0, 1 - epoch / (h_noise_anneal * num_epochs))
    }
    
    batches <- make_batches(
      n = n,
      batch_size = batch_size,
      shuffle = TRUE,
      drop_last = drop_last,
      batches_per_epoch = batches_per_epoch,
      full_batch_n = full_batch_n
    )
    
    epoch_loss_h_sum <- c(0, 0, 0)
    epoch_loss_f_sum <- c(0, 0, 0)
    epoch_weight_sum <- 0
    
    for (idx in batches) {
      
      b <- length(idx)
      
      Z_b <- Z[idx, ]
      X_b <- X[idx, ]
      Y_b <- Y[idx, ]
      
      optim_gen_hf$zero_grad()
      
      # ----------------------------------------------------------------------
      # Sample H ~ N(0, I) for h-loss
      # ----------------------------------------------------------------------
      H_true <- torch_randn(b, h_dim, device = device)
      
      # ----------------------------------------------------------------------
      # Generate X from Z using frozen g
      # ----------------------------------------------------------------------
      eps_x1 <- torch_randn(b, gen_g$noise_dim, device = device)
      eps_x2 <- torch_randn(b, gen_g$noise_dim, device = device)
      
      gen_X1 <- gen_g(Z_b, eps_x1)
      gen_X2 <- gen_g(Z_b, eps_x2)
      
      # ----------------------------------------------------------------------
      # Generate H from generated X and Z
      # ----------------------------------------------------------------------
      eps_h1 <- torch_randn(b, epsh_dim, device = device)
      eps_h2 <- torch_randn(b, epsh_dim, device = device)
      
      gen_H1 <- gen_h(gen_X1, Z_b, eps_h1)
      gen_H2 <- gen_h(gen_X2, Z_b, eps_h2)
      
      # ----------------------------------------------------------------------
      # Generate H from observed raw X and Z
      # ----------------------------------------------------------------------
      eps_h1_in <- torch_randn(b, epsh_dim, device = device)
      eps_h2_in <- torch_randn(b, epsh_dim, device = device)
      
      H1_in <- gen_h(X_b, Z_b, eps_h1_in)
      H2_in <- gen_h(X_b, Z_b, eps_h2_in)
      
      # ----------------------------------------------------------------------
      # Explicit H regularization:
      # Replace alpha fraction of entries in H1_in and H2_in by noise.
      # ----------------------------------------------------------------------
      mask <- (torch_rand_like(H1_in) < alpha)$to(dtype = torch_float())
      
      noise1 <- torch_randn_like(H1_in)
      noise2 <- torch_randn_like(H2_in)
      
      H1_in <- H1_in * (1 - mask) + noise1 * mask
      H2_in <- H2_in * (1 - mask) + noise2 * mask
      
      # ----------------------------------------------------------------------
      # Generate Y from raw X and generated H
      # ----------------------------------------------------------------------
      eps_y1 <- torch_randn(b, epsy_dim, device = device)
      eps_y2 <- torch_randn(b, epsy_dim, device = device)
      
      Y1_gen <- gen_f(X_b, H1_in, eps_y1)
      Y2_gen <- gen_f(X_b, H2_in, eps_y2)
      
      # ----------------------------------------------------------------------
      # Compute energy losses
      # ----------------------------------------------------------------------
      if (beta == 1) {
        loss_h <- energyloss(
          x0 = H_true,
          x = gen_H1,
          xp = gen_H2,
          verbose = TRUE
        )
        
        loss_f <- energyloss(
          x0 = Y_b,
          x = Y1_gen,
          xp = Y2_gen,
          verbose = TRUE
        )
      } else {
        loss_h <- energylossbeta(
          x0 = H_true,
          x = gen_H1,
          xp = gen_H2,
          beta = beta,
          verbose = TRUE
        )
        
        loss_f <- energylossbeta(
          x0 = Y_b,
          x = Y1_gen,
          xp = Y2_gen,
          beta = beta,
          verbose = TRUE
        )
      }
      
      loss_total <- loss_h[[1]] + loss_f[[1]]
      
      batch_loss_h <- sapply(loss_h, as.numeric)
      batch_loss_f <- sapply(loss_f, as.numeric)
      
      epoch_loss_h_sum <- epoch_loss_h_sum + b * batch_loss_h
      epoch_loss_f_sum <- epoch_loss_f_sum + b * batch_loss_f
      epoch_weight_sum <- epoch_weight_sum + b
      
      loss_total$backward()
      optim_gen_hf$step()
    }
    
    loss_vec_h[epoch, ] <- signif(epoch_loss_h_sum / epoch_weight_sum, 3)
    loss_vec_f[epoch, ] <- signif(epoch_loss_f_sum / epoch_weight_sum, 3)
    
    loss_vec_hf[epoch, ] <- signif(
      loss_vec_h[epoch, ] + loss_vec_f[epoch, ],
      3
    )
    
    if (!silent && epoch %in% print_at) {
      if (epoch == 1) {
        train_mode <- get_batch_mode(batches, n)
        cat("\nTraining gen_h and gen_f (Step II, ", train_mode, ")\n", sep = "")
      }
      
      cat(sprintf(
        "%3d %% complete, epoch: %5d | batches: %4d | h: %.3f %.3f %.3f | f: %.3f %.3f %.3f\n",
        round(100 * epoch / num_epochs),
        epoch,
        length(batches),
        loss_vec_h[epoch, 1],
        loss_vec_h[epoch, 2],
        loss_vec_h[epoch, 3],
        loss_vec_f[epoch, 1],
        loss_vec_f[epoch, 2],
        loss_vec_f[epoch, 3]
      ))
    }
  }
  
  # Freeze models
  for (param in c(gen_h$parameters, gen_f$parameters)) {
    param$requires_grad_(FALSE)
  }
  
  gen_h$eval()
  gen_f$eval()
  
  # Metadata
  gen_h$x_dim <- x_dim
  gen_h$z_dim <- z_dim
  gen_h$x_emb_dim <- x_emb_dim_h
  gen_h$z_emb_dim <- z_emb_dim_h
  gen_h$x_encoder_type <- x_encoder_type_h
  gen_h$z_encoder_type <- z_encoder_type_h
  gen_h$warn_dim_threshold <- warn_dim_threshold
  gen_h$out_dim <- out_dim_h
  gen_h$noise_dim <- epsh_dim
  
  gen_f$x_dim <- x_dim
  gen_f$x_emb_dim <- x_emb_dim_f
  gen_f$x_encoder_type <- x_encoder_type_f
  gen_f$warn_dim_threshold <- warn_dim_threshold
  gen_f$h_dim <- h_dim
  gen_f$out_dim <- out_dim_f
  gen_f$noise_dim <- epsy_dim
  
  return(list(
    gen_h = gen_h,
    gen_f = gen_f,
    loss_vec_hf = loss_vec_hf,
    loss_vec_h = loss_vec_h,
    loss_vec_f = loss_vec_f
  ))
}


################################################################################
# train_gen_f_engression
#
# Engression baseline:
#   f(X, noise_H, eps_Y) -> Y
#
# No g.
# No h.
# No Z needed.
################################################################################

train_gen_f_engression <- function(X, Y,
                                   epsh_dim = 50,
                                   epsy_dim = 50,
                                   h_dim = NULL,
                                   x_emb_dim_f = 128,
                                   x_encoder_type_f = "none",
                                   warn_dim_threshold = 3,
                                   hidden_dim = 100,
                                   num_layer = 3,
                                   num_epochs = 1000,
                                   batch_size = 512,
                                   batches_per_epoch = NULL,
                                   drop_last = TRUE,
                                   full_batch_n = 10000,
                                   lr = 1e-3,
                                   beta = 1,
                                   silent = FALSE,
                                   device = device) {
  
  n <- nrow(X)
  
  if (is.null(dim(Y))) {
    Y <- matrix(Y, ncol = 1)
  }
  
  x_dim <- ncol(X)
  out_dim_f <- ncol(Y)
  
  if (is.null(h_dim)) {
    h_dim <- min(32, x_dim)
  }
  
  # --------------------------------------------------------------------------
  # Engression f model:
  #   f(X, noise_H, eps_Y) -> Y
  # --------------------------------------------------------------------------
  gen_f <- model_f(
    x_dim = x_dim,
    h_dim = h_dim,
    epsy_dim = epsy_dim,
    x_emb_dim = x_emb_dim_f,
    x_encoder_type = x_encoder_type_f,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_f,
    num_layer = num_layer
  )
  
  gen_f$to(device = device)
  gen_f$train()
  
  optim_gen_f <- optim_adam(gen_f$parameters, lr = lr)
  
  X <- torch_tensor(X, dtype = torch_float(), device = device)
  Y <- torch_tensor(Y, dtype = torch_float(), device = device)
  
  loss_vec_f <- matrix(nrow = num_epochs, ncol = 3)
  colnames(loss_vec_f) <- c(
    "Energy loss",
    "E(||U-Uhat||)",
    "E(||Uhat-Uhat'||)"
  )
  
  print_at <- pmax(1, floor(seq(1, num_epochs, length = 11)))
  
  for (epoch in seq_len(num_epochs)) {
    
    batches <- make_batches(
      n = n,
      batch_size = batch_size,
      shuffle = TRUE,
      drop_last = drop_last,
      batches_per_epoch = batches_per_epoch,
      full_batch_n = full_batch_n
    )
    
    epoch_loss_sum <- c(0, 0, 0)
    epoch_weight_sum <- 0
    
    for (idx in batches) {
      
      b <- length(idx)
      
      X_b <- X[idx, ]
      Y_b <- Y[idx, ]
      
      optim_gen_f$zero_grad()
      
      H1 <- torch_randn(b, h_dim, device = device)
      H2 <- torch_randn(b, h_dim, device = device)
      
      eps_y1 <- torch_randn(b, epsy_dim, device = device)
      eps_y2 <- torch_randn(b, epsy_dim, device = device)
      
      Y1_gen <- gen_f(X_b, H1, eps_y1)
      Y2_gen <- gen_f(X_b, H2, eps_y2)
      
      if (beta == 1) {
        loss_f <- energyloss(
          x0 = Y_b,
          x = Y1_gen,
          xp = Y2_gen,
          verbose = TRUE
        )
      } else {
        loss_f <- energylossbeta(
          x0 = Y_b,
          x = Y1_gen,
          xp = Y2_gen,
          beta = beta,
          verbose = TRUE
        )
      }
      
      batch_loss <- sapply(loss_f, as.numeric)
      
      epoch_loss_sum <- epoch_loss_sum + b * batch_loss
      epoch_weight_sum <- epoch_weight_sum + b
      
      loss_f[[1]]$backward()
      optim_gen_f$step()
    }
    
    loss_vec_f[epoch, ] <- signif(epoch_loss_sum / epoch_weight_sum, 3)
    
    if (!silent && epoch %in% print_at) {
      if (epoch == 1) {
        train_mode <- get_batch_mode(batches, n)
        cat("\nTraining engression f only (", train_mode, ")\n", sep = "")
      }
      
      cat(sprintf(
        "%3d %% complete, epoch: %5d | batches: %4d | f: %.3f %.3f %.3f\n",
        round(100 * epoch / num_epochs),
        epoch,
        length(batches),
        loss_vec_f[epoch, 1],
        loss_vec_f[epoch, 2],
        loss_vec_f[epoch, 3]
      ))
    }
  }
  
  for (param in gen_f$parameters) {
    param$requires_grad_(FALSE)
  }
  
  gen_f$eval()
  
  gen_f$x_dim <- x_dim
  gen_f$x_emb_dim <- x_emb_dim_f
  gen_f$x_encoder_type <- x_encoder_type_f
  gen_f$warn_dim_threshold <- warn_dim_threshold
  gen_f$h_dim <- h_dim
  gen_f$out_dim <- out_dim_f
  gen_f$noise_dim <- epsy_dim
  
  return(list(
    gen_f = gen_f,
    loss_vec_f = loss_vec_f
  ))
}