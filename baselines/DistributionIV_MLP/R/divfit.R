################################################################################
# Adapted DIV fit function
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


divfit <- function(Z, X, Y, W = NULL,
                   epsx_dim = 50,
                   epsy_dim = 50,
                   epsh_dim = 50,
                   z_emb_dim_g = 32,
                   x_emb_dim_f = 128,
                   z_encoder_type_g = "none",
                   x_encoder_type_f = "none",
                   warn_dim_threshold = 3,
                   use_bn_z_g = TRUE,
                   use_bn_x_f = TRUE,
                   hidden_dim = 100,
                   num_layer = 3,
                   num_epochs = 1000,
                   batch_size = 512,
                   batches_per_epoch = NULL,
                   drop_last = TRUE,
                   lr = 1e-3,
                   beta = 1,
                   silent = FALSE) {
  
  # --------------------------------------------------------------------------
  # Torch guard
  # --------------------------------------------------------------------------
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop(
      "This function requires the 'torch' package. Install it with install.packages('torch').",
      call. = FALSE
    )
  }
  
  torch_ok <- tryCatch({
    tmp <- torch::torch_tensor(1)
    invisible(tmp)
    TRUE
  }, error = function(e) {
    message("Torch smoke test failed: ", conditionMessage(e))
    FALSE
  })
  
  if (!isTRUE(torch_ok)) {
    stop(
      "Torch backend is not usable in this R session.",
      call. = FALSE
    )
  }
  
  device <- use_device()
  
  # --------------------------------------------------------------------------
  # Input checks
  # --------------------------------------------------------------------------
  assert_count(epsh_dim)
  assert_count(epsx_dim)
  assert_count(epsy_dim)
  assert_count(z_emb_dim_g)
  assert_count(x_emb_dim_f)
  assert_count(hidden_dim)
  assert_count(num_layer)
  assert_count(num_epochs)
  assert_numeric(lr, len = 1, any.missing = FALSE, lower = 0)
  assert_logical(silent)
  assert_numeric(beta, lower = 0.01, upper = 1.99)
  
  z_encoder_type_g <- match.arg(
    z_encoder_type_g,
    choices = c("none", "linear", "mlp", "lookup")
  )
  
  x_encoder_type_f <- match.arg(
    x_encoder_type_f,
    choices = c("none", "linear", "mlp", "lookup")
  )
  
  # --------------------------------------------------------------------------
  # Dimensions
  # --------------------------------------------------------------------------
  n <- nrow(X)
  
  z_dim <- ncol(Z)
  x_dim <- ncol(X)
  y_dim <- ncol(Y)
  
  w_dim <- ifelse(is.null(W), 0, ncol(W))
  
  out_dim_g <- x_dim
  out_dim_f <- y_dim
  
  # --------------------------------------------------------------------------
  # Generators
  # --------------------------------------------------------------------------
  gen_g <- model_div_g(
    z_dim = z_dim,
    epsx_dim = epsx_dim,
    epsh_dim = epsh_dim,
    z_emb_dim = z_emb_dim_g,
    z_encoder_type = z_encoder_type_g,
    w_dim = w_dim,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_g,
    num_layer = num_layer,
    use_bn_z = use_bn_z_g
  )
  
  gen_f <- model_div_f(
    x_dim = x_dim,
    epsy_dim = epsy_dim,
    epsh_dim = epsh_dim,
    x_emb_dim = x_emb_dim_f,
    x_encoder_type = x_encoder_type_f,
    w_dim = w_dim,
    warn_dim_threshold = warn_dim_threshold,
    hidden_dim = hidden_dim,
    out_dim = out_dim_f,
    num_layer = num_layer,
    use_bn_x = use_bn_x_f
  )
  
  gen_g$to(device = device)
  gen_f$to(device = device)
  
  gen_g$train()
  gen_f$train()
  
  # --------------------------------------------------------------------------
  # Optimizer
  # --------------------------------------------------------------------------
  params <- c(gen_g$parameters, gen_f$parameters)
  optim_gen <- torch::optim_adam(params, lr = lr)
  
  # --------------------------------------------------------------------------
  # Tensors
  # --------------------------------------------------------------------------
  Z <- torch::torch_tensor(Z, dtype = torch::torch_float(), device = device)
  X <- torch::torch_tensor(X, dtype = torch::torch_float(), device = device)
  Y <- torch::torch_tensor(Y, dtype = torch::torch_float(), device = device)
  
  if (!is.null(W)) {
    W <- torch::torch_tensor(W, dtype = torch::torch_float(), device = device)
  }
  
  # --------------------------------------------------------------------------
  # Loss tracking
  # --------------------------------------------------------------------------
  loss_vec <- matrix(nrow = num_epochs, ncol = 3)
  colnames(loss_vec) <- c(
    "Energy loss",
    "E(||U-Uhat||)",
    "E(||Uhat-Uhat'||)"
  )
  
  print_at <- pmax(1, floor(seq(1, num_epochs, length = 11)))
  
  # --------------------------------------------------------------------------
  # Training loop
  # --------------------------------------------------------------------------
  for (epoch in 1:num_epochs) {
    
    batches <- make_batches(
      n = n,
      batch_size = batch_size,
      shuffle = TRUE,
      drop_last = drop_last,
      batches_per_epoch = batches_per_epoch
    )
    
    epoch_loss_sum <- c(0, 0, 0)
    epoch_weight_sum <- 0
    
    for (idx in batches) {
      
      b <- length(idx)
      
      Z_b <- Z[idx, ]
      X_b <- X[idx, ]
      Y_b <- Y[idx, ]
      
      W_b <- NULL
      if (!is.null(W)) {
        W_b <- W[idx, ]
      }
      
      x0_in_loss <- torch::torch_cat(
        list(X_b, Y_b),
        dim = 2
      )
      
      optim_gen$zero_grad()
      
      # Gaussian noise
      eps_x1 <- torch::torch_randn(b, epsx_dim, device = device)
      eps_y1 <- torch::torch_randn(b, epsy_dim, device = device)
      eps_h1 <- torch::torch_randn(b, epsh_dim, device = device)
      
      eps_x2 <- torch::torch_randn(b, epsx_dim, device = device)
      eps_y2 <- torch::torch_randn(b, epsy_dim, device = device)
      eps_h2 <- torch::torch_randn(b, epsh_dim, device = device)
      
      # g forward: Z -> X
      gen_X1 <- gen_g(Z_b, eps_x1, eps_h1, W_b)
      gen_X2 <- gen_g(Z_b, eps_x2, eps_h2, W_b)
      
      # f forward: X -> Y
      gen_Y1 <- gen_f(gen_X1, eps_y1, eps_h1, W_b)
      gen_Y2 <- gen_f(gen_X2, eps_y2, eps_h2, W_b)
      
      gen_XY1 <- torch::torch_cat(
        list(gen_X1, gen_Y1),
        dim = 2
      )
      
      gen_XY2 <- torch::torch_cat(
        list(gen_X2, gen_Y2),
        dim = 2
      )
      
      # Energy loss on joint (X, Y)
      if (beta == 1) {
        loss_fct <- energyloss(
          x0 = x0_in_loss,
          x = gen_XY1,
          xp = gen_XY2,
          verbose = TRUE
        )
      } else {
        loss_fct <- energylossbeta(
          x0 = x0_in_loss,
          x = gen_XY1,
          xp = gen_XY2,
          beta = beta,
          verbose = TRUE
        )
      }
      
      batch_loss <- sapply(loss_fct, as.numeric)
      
      epoch_loss_sum <- epoch_loss_sum + b * batch_loss
      epoch_weight_sum <- epoch_weight_sum + b
      
      loss_fct[[1]]$backward()
      optim_gen$step()
    }
    
    loss_vec[epoch, ] <- signif(epoch_loss_sum / epoch_weight_sum, 3)
    
    if (!silent && epoch %in% print_at) {
      if (epoch == 1) {
        train_mode <- get_batch_mode(batches, n)
        cat("\nTraining DIV model with ", train_mode, "\n", sep = "")
        cat("Encoder config - gen_g:", z_encoder_type_g, "| gen_f:", x_encoder_type_f, "\n")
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
      
      print(loss_vec[epoch, ])
    }
  }
  
  # --------------------------------------------------------------------------
  # Freeze / eval mode
  # --------------------------------------------------------------------------
  for (param in c(gen_g$parameters, gen_f$parameters)) {
    param$requires_grad_(FALSE)
  }
  
  gen_g$eval()
  gen_f$eval()
  
  gen_g$out_dim <- out_dim_g
  gen_g$noise_dim <- epsx_dim + epsh_dim
  gen_g$epsx_dim <- epsx_dim
  gen_g$epsh_dim <- epsh_dim
  gen_g$z_dim <- z_dim
  gen_g$z_emb_dim <- z_emb_dim_g
  gen_g$z_encoder_type <- z_encoder_type_g
  
  gen_f$out_dim <- out_dim_f
  gen_f$noise_dim <- epsy_dim + epsh_dim
  gen_f$epsy_dim <- epsy_dim
  gen_f$epsh_dim <- epsh_dim
  gen_f$x_dim <- x_dim
  gen_f$x_emb_dim <- x_emb_dim_f
  gen_f$x_encoder_type <- x_encoder_type_f
  
  # --------------------------------------------------------------------------
  # Tensor to matrix helper
  # --------------------------------------------------------------------------
  tensor_to_matrix <- function(tensor, ncol_out) {
    arr <- torch::as_array(tensor$to(device = torch::torch_device("cpu")))
    matrix(arr, ncol = ncol_out)
  }
  
  # --------------------------------------------------------------------------
  # Predictors used by predict.DIV()
  # --------------------------------------------------------------------------
  DIV_f <- function(x, w = NULL) {
    gen_f$eval()
    
    x_tensor <- torch::torch_tensor(
      x,
      dtype = torch::torch_float(),
      device = device
    )
    
    w_tensor <- NULL
    if (!is.null(w)) {
      w_tensor <- torch::torch_tensor(
        w,
        dtype = torch::torch_float(),
        device = device
      )
    }
    
    noise_y <- torch::torch_randn(
      nrow(x),
      epsy_dim,
      device = device
    )
    
    noise_h <- torch::torch_randn(
      nrow(x),
      epsh_dim,
      device = device
    )
    
    y_gen <- gen_f(
      X_raw = x_tensor,
      eps_y = noise_y,
      eps_h = noise_h,
      W = w_tensor
    )
    
    tensor_to_matrix(y_gen, out_dim_f)
  }
  
  DIV_g <- function(z, w = NULL) {
    gen_g$eval()
    
    z_tensor <- torch::torch_tensor(
      z,
      dtype = torch::torch_float(),
      device = device
    )
    
    w_tensor <- NULL
    if (!is.null(w)) {
      w_tensor <- torch::torch_tensor(
        w,
        dtype = torch::torch_float(),
        device = device
      )
    }
    
    noise_x <- torch::torch_randn(
      nrow(z),
      epsx_dim,
      device = device
    )
    
    noise_h <- torch::torch_randn(
      nrow(z),
      epsh_dim,
      device = device
    )
    
    x_gen <- gen_g(
      Z = z_tensor,
      eps_x = noise_x,
      eps_h = noise_h,
      W = w_tensor
    )
    
    tensor_to_matrix(x_gen, out_dim_g)
  }
  
  list(
    DIV_f = DIV_f,
    DIV_g = DIV_g,
    gen_g = gen_g,
    gen_f = gen_f,
    loss_vec = loss_vec,
    z_encoder_type_g = z_encoder_type_g,
    x_encoder_type_f = x_encoder_type_f
  )
}