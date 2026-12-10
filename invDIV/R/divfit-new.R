################################################################################
# Distributional IV Model Fit Functions
################################################################################

invdivfit <- function(Z, X, Y, ...,
                      pretrained_g = NULL,
                      pretrained_h = NULL,
                      pretrained_f = NULL,
                      phase = c("all", "I", "II"),
                      engression = FALSE,
                      device = NULL) {
  
  phase <- match.arg(phase)
  
  if (is.null(device)) {
    device <- use_device()
  }
  
  args <- list(...)
  
  # --------------------------------------------------------------------------
  # Guard against ambiguous / duplicate naming conventions
  # --------------------------------------------------------------------------
  if ("z_encoder_type_g" %in% names(args) && "z_encoder_type" %in% names(args)) {
    stop(
      "Please use only one of 'z_encoder_type_g' and 'z_encoder_type'. ",
      "For invdivfit(), prefer 'z_encoder_type_g'.",
      call. = FALSE
    )
  }
  
  if ("z_emb_dim_g" %in% names(args) && "z_emb_dim" %in% names(args)) {
    stop(
      "Please use only one of 'z_emb_dim_g' and 'z_emb_dim'. ",
      "For invdivfit(), prefer 'z_emb_dim_g'.",
      call. = FALSE
    )
  }
  
  # Remove arguments that are passed explicitly below.
  # This prevents errors like:
  # "formal argument ... matched by multiple actual arguments"
  fixed_args_g <- c("Z", "X", "device")
  fixed_args_hf <- c("Z", "X", "Y", "epsH", "gen_g", "device")
  fixed_args_f <- c("X", "Y", "device")
  
  # --------------------------------------------------------------------------
  # Engression shortcut:
  #   train only f(X, noise_H, eps_Y) -> Y
  # --------------------------------------------------------------------------
  if (isTRUE(engression)) {
    
    args_f <- args[names(args) %in% names(formals(train_gen_f_engression))]
    args_f <- args_f[!(names(args_f) %in% fixed_args_f)]
    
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
    args_g <- args_g[!(names(args_g) %in% fixed_args_g)]
    
    # invdivfit()/invdiv() may use z_emb_dim_g,
    # but train_gen_g() expects z_emb_dim.
    if ("z_emb_dim_g" %in% names(args)) {
      args_g$z_emb_dim <- args$z_emb_dim_g
    }
    
    # invdivfit()/invdiv() may use z_encoder_type_g,
    # but train_gen_g() expects z_encoder_type.
    if ("z_encoder_type_g" %in% names(args)) {
      args_g$z_encoder_type <- args$z_encoder_type_g
    }
    
    # Remove aliases that train_gen_g() does not know.
    args_g$z_emb_dim_g <- NULL
    args_g$z_encoder_type_g <- NULL
    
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
      stop("pretrained_g must be provided when phase is not 'all' or 'I'.", call. = FALSE)
    }
    
    gen_g <- pretrained_g
    loss_vec_g <- NULL
  }
  
  # --------------------------------------------------------------------------
  # Phase II: Train gen_h and gen_f
  # --------------------------------------------------------------------------
  if (phase %in% c("all", "II")) {
    
    if (is.null(gen_g)) {
      stop("gen_g is required for Phase II training.", call. = FALSE)
    }
    
    args_hf <- args[names(args) %in% names(formals(train_gen_hf))]
    args_hf <- args_hf[!(names(args_hf) %in% fixed_args_hf)]
    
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
  
  # --------------------------------------------------------------------------
  # Return
  # --------------------------------------------------------------------------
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