#' Check and Preprocess Input Data
#'
#' This function checks whether input data is a data frame, matrix, vector,
#' or factor variable, and converts it to a numeric matrix.
#'
#' @param input A data frame, matrix, vector,
#' or factor variable to be converted to a numeric matrix.
#'
#' @return A numeric matrix corresponding to the input data frame.
#'
#' @keywords internal

check_input <- function(input) {
  if (is.matrix(input)) {
  } else if (is.data.frame(input)) {
    input <- dftomat(input)
  } else if (is.vector(input) && !is.list(input)) {
    input <- dftomat(as.data.frame(input))
  } else if (is.factor(input)) {
    # Get the name of the factor variable
    var_name <- deparse(substitute(input))
    fac_to_df <- data.frame(input)
    fac_to_df <- dftomat(fac_to_df)
    # Rename the columns using the factor variable name
    colnames(fac_to_df) <- paste(var_name, levels(input), sep = "_")
    input <- fac_to_df
  } else {
    # If it's none of the above types, stop with an error message
    stop("Input must be a data frame, matrix, vector, or factor variable.")
  }
  return(input)
}
