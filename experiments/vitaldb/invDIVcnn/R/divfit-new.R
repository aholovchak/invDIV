################################################################################
# Distributional IV Model Fit Functions
################################################################################

invdivfit <- function(Z, X, Y, ...,
                      pretrained_g = NULL,
                      pretrained_h = NULL,
                      pretrained_f = NULL,
                      phase = c("all", "I", "II"),
                      engression = FALSE,
                      device = device) {
  
  phase <- match.arg(phase)
  device <- use_device()
  args <- list(...)
  
  # --------------------------------------------------------------------------
  # Engression shortcut:
  #   train only f(X, noise_H, eps_Y) -> Y
  # --------------------------------------------------------------------------
  if (isTRUE(engression)) {
    
    args_f <- args[names(args) %in% names(formals(train_gen_f_engression))]
    
    f_out <- do.call(
      train_gen_f_engression,
      c(
        list(
          X = X,
          Y = Y,
          device = device
        ),
        args_f
      )
    )
    
    return(list(
      gen_g = NULL,
      gen_h = NULL,
      gen_f = f_out$gen_f,
      
      loss_vec_g = NULL,
      loss_vec_hf = NULL,
      loss_vec_h = NULL,
      loss_vec_f = f_out$loss_vec_f
    ))
  }
  
  # --------------------------------------------------------------------------
  # Phase I: Train gen_g
  # --------------------------------------------------------------------------
  if (phase %in% c("all", "I")) {
    
    args_g <- args[names(args) %in% names(formals(train_gen_g))]
    
    # Important:
    # invdiv() uses z_emb_dim_g, but train_gen_g() expects z_emb_dim.
    if ("z_emb_dim_g" %in% names(args)) {
      args_g$z_emb_dim <- args$z_emb_dim_g
    }
    
    g_out <- do.call(
      train_gen_g,
      c(
        list(
          Z = Z,
          X = X,
          device = device
        ),
        args_g
      )
    )
    
    gen_g <- g_out$gen_g
    loss_vec_g <- g_out$loss_vec_g
    
  } else {
    
    if (is.null(pretrained_g)) {
      stop("pretrained_g must be provided when phase is not 'all' or 'I'.")
    }
    
    gen_g <- pretrained_g
    loss_vec_g <- NULL
  }
  
  # --------------------------------------------------------------------------
  # Phase II: Train gen_h and gen_f
  # --------------------------------------------------------------------------
  if (phase %in% c("all", "II")) {
    
    if (is.null(gen_g)) {
      stop("gen_g is required for Phase II training.")
    }
    
    args_hf <- args[names(args) %in% names(formals(train_gen_hf))]
    
    hf_out <- do.call(
      train_gen_hf,
      c(
        list(
          Z = Z,
          X = X,
          Y = Y,
          epsH = NULL,
          gen_g = gen_g,
          device = device
        ),
        args_hf
      )
    )
    
    gen_h <- hf_out$gen_h
    gen_f <- hf_out$gen_f
    
    loss_vec_hf <- hf_out$loss_vec_hf
    loss_vec_h <- hf_out$loss_vec_h
    loss_vec_f <- hf_out$loss_vec_f
    
  } else {
    
    gen_h <- pretrained_h
    gen_f <- pretrained_f
    
    loss_vec_hf <- NULL
    loss_vec_h <- NULL
    loss_vec_f <- NULL
  }
  
  result <- list(
    gen_g = gen_g,
    gen_h = gen_h,
    gen_f = gen_f,
    
    loss_vec_g = loss_vec_g,
    loss_vec_hf = loss_vec_hf,
    loss_vec_h = loss_vec_h,
    loss_vec_f = loss_vec_f
  )
  
  return(result)
}